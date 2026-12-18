import base64, collections, functools, hashlib, json, mimetypes, pathlib, re, statistics, time, uuid
import requests
from audit_iou import iou, stats
from jsonschema import Draft202012Validator, ValidationError
import argparse
ap=argparse.ArgumentParser(description="Serial cold-frame vLLM timing on an isolated server.")
ap.add_argument("--port",type=int,default=18082)
ap.add_argument("--model",required=True,help="Exact model ID from GET /v1/models")
ap.add_argument("--manifest",required=True,type=pathlib.Path)
ap.add_argument("--images",required=True,type=pathlib.Path)
ap.add_argument("--output",required=True,type=pathlib.Path,help="New run directory")
ap.add_argument("--workload",required=True,choices=["natural","fixed64"])
ap.add_argument("--limit",type=int,help="Optional frame limit for profiler smoke tests")
ap.add_argument("--capture",action="store_true",help="Capture measured requests on a profiler-enabled server")
p=ap.parse_args()
if not 1024<=p.port<=65535 or p.port==8000:
    ap.error("Use an isolated loopback port other than 8000")
fixed=p.workload=="fixed64"
cfg=pathlib.Path(__file__).resolve().parents[1]/"configs"
gt=json.loads(p.manifest.read_text(encoding="utf-8-sig"))
if not gt["frames"] or (p.limit is not None and not 1<=p.limit<=len(gt["frames"])):
    ap.error("Need at least one frame and a valid limit")
if p.limit is not None:
    gt["frames"]=gt["frames"][:p.limit]
photos=p.images.resolve(strict=True)
out=p.output
old=json.loads((cfg/"prompt.json").read_text(encoding="utf-8"))
old["response_format"]={"type":"json_schema","json_schema":{"name":"facade_obstacles","schema":json.loads((cfg/"facade_obstacles_schema.json").read_text(encoding="utf-8"))}}
base=f"http://127.0.0.1:{p.port}"
s=requests.Session(); s.trust_env=False
def get(path):
    r=s.get(base+path,timeout=5); r.raise_for_status(); return r
model=p.model
if model not in [x["id"] for x in get("/v1/models").json()["data"]]:
    ap.error("Server does not advertise the requested model")
out.mkdir(parents=True)
validator=Draft202012Validator(old['response_format']['json_schema']['schema'])
def idle():
    lines=get('/metrics').text.splitlines()
    gauges=[float(x.split()[-1]) for x in lines if x.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{'))]
    assert len(gauges)>=2
    return not any(gauges)
def wait_idle():
    for _ in range(12):
        if idle(): return
        time.sleep(.5)
    raise RuntimeError('Production inference busy; abort rather than queue with it')
prompt0=old['system_prompt']
def save(name, value):
    f=out/name; temp=f.with_suffix('.tmp'); temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8'); temp.replace(f)
def guess_cat(label):
    norm=label.lower()
    return 'grilles' if re.search(r'\b(?:grilles?|grills?|grating|vents?|louv(?:er|re)s?)\b|格[栅柵]|百叶|通风口|排水篦',norm) else 'obstacles'
assert iou([0,0,10,10],[0,0,10,10])==1
save('eval_config.json',{'model':model,'prompts':{'original':prompt0},'user_prompt':old['user_prompt'],'schema':old['response_format'],'ground_truth':gt.get('summary', {}),'scoring':'max one-to-one same category; separately report IoU>=0.3 and 0.5; incomplete boxes excluded from localization only'})
print('OUTPUT',out,flush=True)

import cv2, numpy as np
tmetrics={'queue':'request_queue_time_seconds','prefill':'request_prefill_time_seconds','decode':'request_decode_time_seconds','server_e2e':'e2e_request_latency_seconds','server_ttft':'time_to_first_token_seconds','tpot':'request_time_per_output_token_seconds'}
def metrics():
    wanted={k+suf for k in tmetrics.values() for suf in ('_count','_sum')}|{'mm_cache_hits_total','mm_cache_queries_total','prefix_cache_hits_total','prefix_cache_queries_total'}
    values={}
    for line in get('/metrics').text.splitlines():
        m=re.match(r'^vllm:([a-z0-9_]+)(?:\{[^}]*\})?\s+(\S+)',line)
        if m and m[1] in wanted: values[m[1]]=values.get(m[1],0)+float(m[2])
    return values
def delta(a,b,k):
    return round(b[k]-a[k],8) if k in b and k in a and b[k]>=a[k] else None
def elapsed(t):return 1000*(time.perf_counter()-t)
def scan(f,ns,warm=False):
    path=photos/f['filename']
    assert path.resolve().parent==photos.resolve()
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==f['sha256']
    t=time.perf_counter(); im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR); offline_decode=elapsed(t)
    h,w=im.shape[:2]; assert (w,h)==(1280,720)
    t=time.perf_counter(); part=cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA); resize=elapsed(t)
    t=time.perf_counter(); success,arr=cv2.imencode('.jpg',part,[cv2.IMWRITE_JPEG_QUALITY,88]); jpeg=elapsed(t); assert success
    t=time.perf_counter(); uri='data:image/jpeg;base64,'+base64.b64encode(arr).decode()
    payload={'model':model,'messages':[{'role':'system','content':prompt0},{'role':'user','content':[{'type':'text','text':old['user_prompt']},{'type':'image_url','image_url':{'url':uri},'uuid':f"{ns}-{warm}-{f['task_id']}"}]}],
        'response_format':old['response_format'],'temperature':0,'max_tokens':640,'cache_salt':ns}
    if fixed:
        payload.pop('response_format')
        payload.update(max_tokens=64,min_tokens=64,ignore_eos=True)
    request=json.dumps(payload).encode(); b64json=elapsed(t)
    wait_idle(); m1=metrics()
    t=time.perf_counter()
    resp=s.post(base+'/v1/chat/completions',data=request,headers={'Content-Type':'application/json'},timeout=(3,12))
    http=elapsed(t); resp.raise_for_status()
    t=time.perf_counter(); packet=resp.json(); c=packet['choices'][0]
    schema_ok = None
    error = None
    if fixed:
        if c['finish_reason']!='length' or packet['usage']['completion_tokens']!=64:
            raise RuntimeError("Expected exactly 64 completion tokens")
        result={'detections':[]}
    else:
        try:
            result=json.loads(c['message']['content']); validator.validate(result)
            if c['finish_reason']!='stop': raise ValueError(f"unfinished task: {f['task_id']}")
            schema_ok=True
        except (ValueError, TypeError, ValidationError) as ex:
            schema_ok=False; error=str(ex)[:260]; result={'detections':[]}
    parse=elapsed(t)
    end=metrics()
    ekey=tmetrics['server_e2e']+'_count'
    for _ in range(18):
        if delta(m1,end,ekey)!=0: break
        time.sleep(.055)
        end=metrics()
    if f['task_id']<=2:
        print('DELTAS', {k:delta(m1,end,v+'_count') for k,v in tmetrics.items()},flush=True)
    # Global histograms are usable only when exactly one request incremented
    # the completion and phase counters during this interval.
    phase={}
    for short,key in tmetrics.items():
        val=delta(m1,end,key+'_sum')
        phase[short+'_ms']=round(1000*val,4) if delta(m1,end,key+'_count')==1 and val is not None else None
    trusted=all(phase[k+'_ms'] is not None for k in ('queue','prefill','decode','server_e2e','server_ttft'))
    if not trusted: phase={k:None for k in phase}
    hits={k:delta(m1,end,k) if trusted else None for k in ('mm_cache_hits_total','mm_cache_queries_total','prefix_cache_hits_total','prefix_cache_queries_total')}
    pred=[]; invalid=0
    for x in result['detections']:
        a,b,u,v=x['bbox']; valid=a<u and b<v
        invalid+=not valid
        pred.append({'label':x['label'],'category':guess_cat(x['label']),'xyxy_px':[a*w/1000,b*h/1000,u*w/1000,v*h/1000],'box_valid':valid})
    return {**f,**phase,'e2e_ms':http,'ttft_ms':phase['server_ttft_ms'],'gpu_timing_sample_valid':trusted,'cache':hits,
            'offline_jpeg_load_ms':offline_decode,'resize_ms':resize,'jpeg_ms':jpeg,'base64_and_json_ms':b64json,'prepare_ms':resize+jpeg+b64json,
            'client_json_parse_ms':parse,'jpeg_bytes':int(arr.nbytes),'request_bytes':len(request),'usage':packet['usage'],
            'schema_ok':schema_ok,'schema_error':error,'detections':pred,'invalid_boxes':invalid,'raw':c['message']['content']}
def dist(v):
    v=sorted(x for x in v if x is not None)
    if not v:return None
    pos=.95*(len(v)-1); i=int(pos)
    return {'n':len(v),'p50':round(statistics.median(v),3),'p95':round(v[i]+(pos-i)*(v[min(i+1,len(v)-1)]-v[i]),3)}
ns='source-real-'+uuid.uuid4().hex
warmup=[scan(f,ns,True) for f in gt['frames'][:3]]
save('warmup.json',warmup)
def toggle(start):
    r=s.post(base+("/start_profile" if start else "/stop_profile"),json={},timeout=(4,120))
    r.raise_for_status()
rows=[]
if p.capture: toggle(True)
try:
    for f in gt['frames']:
        rows.append(scan(f,ns));save('source_rows_partial.json',rows)
        print('FRAME',f['task_id'],rows[-1]['gpu_timing_sample_valid'],flush=True)
        time.sleep(.15)
finally:
    if p.capture: toggle(False)
meas={k:dist(r[k] for r in rows) for k in ('offline_jpeg_load_ms','resize_ms','jpeg_ms','base64_and_json_ms','prepare_ms','client_json_parse_ms','queue_ms','prefill_ms','decode_ms','server_e2e_ms','server_ttft_ms','tpot_ms','e2e_ms','jpeg_bytes','request_bytes')}
quality=None if fixed else stats(rows)
valid=[r for r in rows if r['gpu_timing_sample_valid'] and r['usage'].get('completion_tokens',0)>1 and r['cache']['mm_cache_hits_total']==0]
top=[r for r in sorted(valid,key=lambda x:x['server_e2e_ms'],reverse=True)[:5]]
phase_shares={}
for subset,group in [('all',valid),('slowest5',top)]:
    denom=sum(r['server_e2e_ms'] for r in group)
    phase_shares[subset]= {'frames':[r['task_id'] for r in group], **{k:round(100*sum(r[k+'_ms'] for r in group)/denom,2) for k in ('queue','prefill','decode')} } if denom else {}
cache_tot={k:sum(r['cache'][k] or 0 for r in rows) for k in rows[0]['cache']}
summary={'workload':p.workload,'model':model,'quality':quality,'measurements':meas,'cache_totals':cache_tot,'total_completion_tokens':sum(r['usage']['completion_tokens'] for r in rows),'valid_cold_frames':sum(r['gpu_timing_sample_valid'] and r['cache']['mm_cache_hits_total']==0 for r in rows),'phase_shares_percent_of_server_e2e':phase_shares,'prompt_config':'configs/prompt.json','request':'source prompt; nonstream; 640x360 INTER_AREA JPEG q88; unique image UUID, shared isolated prefix salt; original snapshots were JPEG already','healthy':get('/health').status_code}
save('source_baseline.json',{'summary':summary,'rows':rows})
print(json.dumps(summary,ensure_ascii=False),flush=True)
