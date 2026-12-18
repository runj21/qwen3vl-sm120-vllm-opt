import argparse,hashlib,json,os,shutil,struct
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["VLLM_NO_USAGE_STATS"]="1"
os.environ["OMP_NUM_THREADS"]="2"
ap=argparse.ArgumentParser(description="Build a separate CPU-only NVFP4 checkpoint with an FP8 LM head.")
ap.add_argument("--source",required=True,type=Path)
ap.add_argument("--output",required=True,type=Path)
args=ap.parse_args()
src=args.source.resolve(strict=True)
dst=args.output.resolve()
stage=dst.with_name(dst.name+".building")
if dst in src.parents or src in dst.parents or dst==src or stage==src:
    ap.error("source and output must be independent directories")
if dst.exists() or stage.exists():
    ap.error("destination or staging directory already exists")
if shutil.disk_usage(dst.parent).free<=9_000_000_000:
    ap.error("require more than 9 GB free on the destination filesystem")
import torch,numpy as np
from safetensors import safe_open
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig as CT
from vllm.model_executor.layers.quantization.compressed_tensors.utils import find_matched_target,should_ignore_layer
p=src/"model.safetensors"
stage.mkdir()
head="lm_head.weight"; scale="lm_head.weight_scale"; embed="model.language_model.embed_tokens.weight"
def readheader(p):
    with p.open("rb") as f:
        n=struct.unpack("<Q",f.read(8))[0]
        return 8+n,json.loads(f.read(n))
off,orig=readheader(p)
assert orig[head]["shape"]==orig[embed]["shape"]==[151936,2560] and orig[head]["dtype"]==orig[embed]["dtype"]=="BF16"
assert scale not in orig
def span(x):return x["data_offsets"][1]-x["data_offsets"][0]
def chunks(f,n,unit=8*1024*1024):
    while n:
        b=f.read(min(n,unit))
        if not b: raise EOFError
        n-=len(b); yield b
cfg=json.loads((src/"config.json").read_text())
assert cfg["tie_word_embeddings"] and cfg["text_config"]["tie_word_embeddings"]
cfg["tie_word_embeddings"]=cfg["text_config"]["tie_word_embeddings"]=False
q=cfg["quantization_config"]
q["ignore"].remove("lm_head")
q["config_groups"]["lm_head_fp8"]={"targets":["lm_head"],"format":"float-quantized",
 "weights":{"num_bits":8,"type":"float","strategy":"channel","symmetric":True,"dynamic":False},
 "input_activations":None,"output_activations":None}
m=CT._quantization_scheme_map_from_config(q)
assert m["Linear"]["format"]=="nvfp4-pack-quantized"
assert not should_ignore_layer("lm_head",q["ignore"],{})
assert find_matched_target("lm_head",type("ParallelLMHead",(),{})(),m.keys(),{})=="lm_head"
assert CT._is_fp8_w8a16(m["lm_head"]["weights"],m["lm_head"]["input_activations"])
for f in src.iterdir():
    if f.is_file() and f.name in {"tokenizer.json","tokenizer_config.json","special_tokens_map.json","chat_template.jinja","chat_template.json","preprocessor_config.json","processor_config.json","video_preprocessor_config.json","generation_config.json","vocab.json","merges.txt","added_tokens.json"}:
        shutil.copyfile(f,stage/f.name)
(stage/"config.json").write_text(json.dumps(cfg,indent=2)+"\n")
log={}
headers={}
if "__metadata__" in orig:headers["__metadata__"]=orig["__metadata__"]
keys=sorted((k for k in orig if k!="__metadata__"),key=lambda k:orig[k]["data_offsets"][0])
keys.insert(keys.index(head)+1,scale)
pos=0
for k in keys:
    dtype,shape,n=("F8_E4M3",[151936,2560],388956160) if k==head else ("F32",[151936,1],607744) if k==scale else (orig[k]["dtype"],orig[k]["shape"],span(orig[k]))
    headers[k]={"dtype":dtype,"shape":shape,"data_offsets":[pos,pos+n]};pos+=n
blob=json.dumps(headers,separators=(",",":")).encode()
blob+=b" "*(-len(blob)%8)
out=stage/p.name
torch.set_num_threads(2)
scales=[]
with p.open("rb") as inf,out.open("xb") as of:
    of.write(struct.pack("<Q",len(blob)));of.write(blob)
    for k in keys:
        if k==scale:
            of.write(b"".join(scales)); continue
        inf.seek(off+orig[k]["data_offsets"][0])
        h=hashlib.sha256()
        for buf in chunks(inf,span(orig[k]),unit=5120*2048 if k==head else 8*1024*1024):
            h.update(buf)
            if k==head:
                w=torch.from_numpy(np.frombuffer(buf,dtype="<u2").copy()).view(torch.bfloat16).reshape(-1,2560).float()
                s=w.abs().amax(dim=1,keepdim=True)/448
                s=torch.where(s>0,s,torch.ones_like(s))
                assert torch.isfinite(s).all()
                z=(w/s).clamp(-448,448).to(torch.float8_e4m3fn)
                of.write(z.view(torch.uint8).numpy().tobytes())
                scales.append(s.numpy().tobytes())
            else:of.write(buf)
        log[k]=h.hexdigest()
assert out.stat().st_size==8+len(blob)+pos
noff,nh=readheader(out);assert nh==headers
with safe_open(str(out),framework="pt",device="cpu") as sf:
    for k in (head,scale,embed):assert sf.get_slice(k).get_shape()==headers[k]["shape"]
    assert sf.get_slice(head).get_dtype()=="F8_E4M3" and sf.get_slice(scale).get_dtype()=="F32" and sf.get_slice(embed).get_dtype()=="BF16"
with out.open("rb") as f:
    for k in keys:
        if k in (head,scale):continue
        f.seek(noff+headers[k]["data_offsets"][0]);h=hashlib.sha256()
        for buf in chunks(f,span(headers[k])):h.update(buf)
        assert h.hexdigest()==log[k],k
cert={"verified":True,"tensor_bytes_before":p.stat().st_size,"tensor_bytes_after":out.stat().st_size,"exactly_verified_unchanged_tensors":len(keys)-2,
      "original_head_equals_embedding":log[head]==log[embed],"embedding_sha256":log[embed],"original_head_sha256":log[head],
      "new_header":{k:headers[k] for k in (head,scale,embed)},"static_dispatch":"CompressedTensorsW8A16Fp8; target lm_head; backbone group unchanged"}
(stage/"build_verification.json").write_text(json.dumps(cert,indent=2))
assert not dst.exists()
stage.rename(dst)
print(json.dumps(cert,indent=2),flush=True)
