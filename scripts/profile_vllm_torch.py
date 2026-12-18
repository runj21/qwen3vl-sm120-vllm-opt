#!/usr/bin/env python3
"""Analyze CUDA timing and LM head correlation from PyTorch Chrome traces."""
import argparse, gzip, json, math, re
from collections import defaultdict
from pathlib import Path

CPU_CAT = {"cpu_op", "cuda_runtime", "cuda_driver"}
GPU_CAT = {"kernel", "gpu_memcpy", "gpu_memset"}
VIT = re.compile(r"Qwen3VLVision|qwen3_vl[^\n]*(_process_image_input|_process_video_input)|\b(_process_image_input|_process_video_input|_execute_mm_encoder|vision_encoder|vit_forward)\b", re.I)
SCHED = re.compile(r"execute_(?:\d+_)?context_(\d+)\([^)]*\)_generation_(\d+)\(")

def union(seq):
    out=[]
    for a,b in sorted(seq):
        if b<=a: continue
        if out and a<=out[-1][1]: out[-1]=(out[-1][0],max(out[-1][1],b))
        else: out.append((a,b))
    return out

def duration(seq):
    return sum(b-a for a,b in seq)

def intersection(a,b):
    i=j=0; s=0.0
    while i<len(a) and j<len(b):
        x,y=a[i]; u,v=b[j]
        s+=max(0,min(y,v)-max(x,u))
        if y<=v:i+=1
        else:j+=1
    return s

def events(path):
    read=gzip.open if path.suffix==".gz" else open
    with read(path,"rt",encoding="utf-8") as f:
        obj=json.load(f)
    for e in obj.get("traceEvents",[]):
        a=e.get("ts"); d=e.get("dur")
        if e.get("ph")!="X" or not isinstance(a,(float,int)) or not isinstance(d,(float,int)): continue
        if not math.isfinite(a) or not math.isfinite(d) or d<=0:continue
        yield a,a+d,str(e.get("name","")),set(str(e.get("cat","")).lower().split(",")),e.get("args",{})

def gaps(intervals):
    ds=sorted((u-b)/1000 for (_,b),(u,_) in zip(intervals,intervals[1:]))
    def pct(q):
        if not ds:return None
        x=(len(ds)-1)*q; i=int(x)
        return ds[i]+(x-i)*(ds[min(i+1,len(ds)-1)]-ds[i])
    return {"count":len(ds),"total_ms":sum(ds),"p50_ms":pct(.5),"p95_ms":pct(.95),"max_ms":max(ds,default=None)}

def analyze(path):
    cpu=[]; gpu=[]; kernels=defaultdict(lambda:[0,0.0]); marks=[]; vision=[]; vision_generic=[]; kinds=defaultdict(int)
    for a,b,n,c,args in events(path):
        if c&CPU_CAT:cpu.append((a,b))
        if c&GPU_CAT:gpu.append((a,b))
        if "kernel" in c:
            k=kernels[n];k[0]+=1;k[1]+=b-a
        if m:=SCHED.search(n):
            marks.append((a,b)); k=("prefill" if int(m[1]) else "")+("decode" if int(m[2]) else "")
            kinds[k or "other"]+=1
        if VIT.search(n) and not c&GPU_CAT:
            # An encoder dispatch wrapper may also be called on empty decode iterations.
            if re.search(r"Qwen3VLVision|_process_image_input|_process_video_input|vision_encoder|vit_forward",n,re.I):
                vision.append((a,b,n))
            else:vision_generic.append(n)
    cu,gu=union(cpu),union(gpu)
    total=sum(x[1] for x in kernels.values())
    top=[{"name":n,"calls":x[0],"total_ms":x[1]/1000,"pct_kernel":100*x[1]/total}
         for n,x in sorted(kernels.items(),key=lambda r:r[1][1],reverse=True)[:15]]
    combined=union(cu+gu)
    val={"trace":path.name,"kernel_calls":sum(x[0] for x in kernels.values()),"kernel_top15":top,
         "scheduler_annotations":dict(kinds),"worker_iteration_gap":gaps(union(marks)),
         "gpu_activity_gap":gaps(gu),"vit":{"state":"explicit_scope" if vision else ("encoder_dispatch_only" if vision_generic else "unverified"),
         "marker_names":sorted({v[2] for v in vision}|set(vision_generic))[:20],
         "explicit_scope_gpu_overlap_ms":intersection(union([(a,b) for a,b,_ in vision]),gu)/1000 if vision and gu else None}}
    if combined and gu:
        wall=combined[-1][1]-combined[0][0]
        c,g,o=duration(cu),duration(gu),intersection(cu,gu)
        val["trace_event_window_ms"]=wall/1000
        val["event_coverage_pct"]={"cpu_only":100*(c-o)/wall,"cuda_only":100*(g-o)/wall,
                                   "overlap":100*o/wall,"neither_recorded":100*(wall-c-g+o)/wall}
    return val

def parse(trace_dir,out):
    files=sorted(f for f in trace_dir.rglob("*") if f.name.endswith((".pt.trace.json",".pt.trace.json.gz",".trace.json",".trace.json.gz")))
    if not files: raise RuntimeError("No PyTorch Chrome trace files found")
    rows=[{**analyze(f),"head":head_attribution(f)} for f in files]
    payload={"definitions":{"cpu":"Union of CPU operators and CUDA host API ranges in each trace, not CPU utilization",
              "cuda":"Union of GPU kernel and transfer ranges in the same trace; percentages share one wall clock",
              "gaps":"Gaps between recorded worker iteration scopes or GPU activities; can include profiler overhead, synchronization, or inter-request idle. No causal attribution.",
              "vit":"Only explicit visual functions/scopes count as trace evidence; overlap does not attribute individual kernels.",
              "top15":"Durations sum per kernel across calls; occupancy coverage separately merges overlaps."},
             "traces":rows}
    with out.open("x",encoding="utf-8") as f:json.dump(payload,f,indent=2,ensure_ascii=False)
    print(out)
    for row in rows:
        print(Path(row["trace"]).name, "kernel calls:",row["kernel_calls"], "ViT:",row["vit"]["state"])
    if not any(row["kernel_calls"] for row in rows):raise RuntimeError("No CUDA events: do not interpret as GPU idle")
    return payload

def head_attribution(path):
    with (gzip.open(path,"rt",encoding="utf-8") if path.suffix==".gz" else path.open(encoding="utf-8")) as f:
        events=json.load(f)["traceEvents"]
    apis={}
    heads={}
    for x in events:
        if x.get("ph")!="X":continue
        if x.get("cat") in ("cuda_runtime","cuda_driver") and "correlation" in x.get("args",{}):apis[x["args"]["correlation"]]=x
        if x.get("cat")=="python_function" and "logits_processor.py" in x.get("name","") and "_apply_head" in x["name"]:
            heads.setdefault((x.get("pid"),x.get("tid")),[]).append(x)
    for key in heads: heads[key].sort(key=lambda x:x["ts"])
    head_k={}
    for x in events:
        if x.get("cat")!="kernel":continue
        a=apis.get(x.get("args",{}).get("correlation"))
        if not a:continue
        ovs=heads.get((a.get("pid"),a.get("tid")),[])
        if not any(y["ts"]<=a["ts"]<=y["ts"]+y["dur"] for y in ovs):continue
        u=head_k.setdefault(x["name"],[0,0,x.get("args",{}).get("correlation")])
        u[0]+=1;u[1]+=x["dur"]/1000
    rows=sorted([dict(name=k,calls=v[0],ms=v[1],sample_correlation=v[2]) for k,v in head_k.items()],key=lambda x:-x["ms"])
    return {"trace":path.name,"head_invocations":sum(map(len,heads.values())),
            "correlated_gpu_ms":sum(x["ms"] for x in rows),"kernels":rows}

if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    args=ap.parse_args()
    parse(args.traces,args.out)
