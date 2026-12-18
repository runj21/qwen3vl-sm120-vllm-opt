"""Re-audit a saved natural benchmark offline without calling vLLM."""
import argparse, collections, functools, json, statistics
from pathlib import Path

def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    ab=x*y
    denom=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-ab
    return ab/denom if denom>0 else 0.0
def match(g,p,th,classed=True):
    m=[[iou(a['xyxy_px'],b['xyxy_px']) if not classed or a['category']==b['category'] else 0 for b in p] for a in g]
    @functools.cache
    def go(k,seen):
        if k==len(g): return (0,0,())
        best=go(k+1,seen)
        for j,score in enumerate(m[k]):
            if score>=th and (seen>>j)&1==0:
                n,total,pairs=go(k+1,seen|(1<<j))
                cur=(n+1,total+score,((k,j,score),)+pairs)
                if cur[:2]>best[:2]: best=cur
        return best
    return go(0,0)[2]
def stats(rows):
    totals={k:{str(th):collections.Counter() for th in (.3,.5)} for k in ('obstacles','grilles')}
    empty_fp=[]; grilles=[]; exact=collections.Counter(); scores=collections.defaultdict(list)
    for r in rows:
        p=[x for x in r['detections'] if x['box_valid']]
        for k,val in r['counts'].items():
            if type(val) is int:
                exact[k+'_n']+=1
                if r['schema_ok'] and sum(o['category']==k for o in r['detections'])==val: exact[k+'_correct']+=1
        if r['counts']=={'obstacles':0,'grilles':0} and r['schema_ok'] and r['detections']: empty_fp.append(r['task_id'])
        if r['status']!='ready': continue
        g=r['boxes']
        r['matches']={}
        for th in (.3,.5):
            pairs=match(g,p,th)
            r['matches'][str(th)]=pairs
            for k in totals:
                c=totals[k][str(th)]
                c['gt']+=sum(o['category']==k for o in g)
                c['pred']+=sum(o['category']==k for o in r['detections'])
                c['tp']+=sum(g[i]['category']==k for i,j,val in pairs)
                if th==.3: scores[k].extend(val for i,j,val in pairs if g[i]['category']==k)
        if any(x['category']=='grilles' for x in g):
            grilles.append({'task_id':r['task_id'],'typed_iou30':max((v for i,j,v in match(g,p,.3) if g[i]['category']=='grilles'),default=0),
                'any_iou':max((iou(a['xyxy_px'],b['xyxy_px']) for a in g if a['category']=='grilles' for b in p),default=0),
                'labels':[x['label'] for x in p]})
    for category in totals.values():
        for c in category.values(): c['fn']=c['gt']-c['tp']; c['fp']=c['pred']-c['tp']
    return {'schema_pass':sum(r['schema_ok'] for r in rows),'bbox_metrics':totals,'count_exact':exact,
         'matched_median_iou_at30':{k:round(statistics.median(v),3) for k,v in scores.items() if v},
          'grille_at_50':{
          'box_only':sum(len(
             match([g for g in r['boxes'] if g['category']=='grilles'],[x for x in r['detections'] if x['box_valid']],.5,False)) for r in rows if r['status']=='ready'),
          'typed':totals['grilles']['0.5']['tp'],'gt':totals['grilles']['0.5']['gt']},
         'empty_fp_frames':empty_fp,'grille_frames':grilles,'ttft_p50_ms':(round(statistics.median(r['ttft_ms'] for r in rows if r['ttft_ms'] is not None),2) if any(r['ttft_ms'] is not None for r in rows) else None),
         'e2e_p50_ms':round(statistics.median(r['e2e_ms'] for r in rows),2)}

if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",required=True,type=Path)
    args=ap.parse_args()
    result=json.loads(args.input.read_text(encoding="utf-8"))
    if result["summary"]["workload"]!="natural":
        ap.error("Audit requires a natural-output result")
    print(json.dumps(stats(result["rows"]),ensure_ascii=False,indent=2))
