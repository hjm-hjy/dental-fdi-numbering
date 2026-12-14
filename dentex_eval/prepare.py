import json, os, random, collections, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch as F

HERE=os.path.dirname(os.path.abspath(__file__))
d=json.load(open(os.path.join(HERE,'train_quadrant_enumeration.json')))
imgs={im['id']:im for im in d['images']}
gt=collections.defaultdict(list)
for a in d['annotations']:
    fdi=(a['category_id_1']+1)*10+(a['category_id_2']+1)
    im=imgs[a['image_id']]; x,y,w,h=a['bbox']
    gt[a['image_id']].append(dict(fdi=fdi, box=[x/im['width'],y/im['height'],(x+w)/im['width'],(y+h)/im['height']]))
eligible=[]; excluded=[]
for iid,im in imgs.items():
    fdis=[g['fdi'] for g in gt[iid]]
    if len(fdis)!=len(set(fdis)) or len(fdis)>32:
        excluded.append(im['file_name'])
    else:
        eligible.append(iid)
print(f"total {len(imgs)} eligible {len(eligible)} excluded {len(excluded)} {excluded}")
rng=random.Random(20261214)
order=eligible[:]; rng.shuffle(order)
prior_ids, eval_ids = order[:150], order[150:450]
split=dict(prior=[imgs[i]['file_name'] for i in prior_ids],
           eval=[imgs[i]['file_name'] for i in eval_ids],
           excluded=excluded,
           gt={imgs[i]['file_name']: gt[i] for i in prior_ids+eval_ids},
           sizes={imgs[i]['file_name']:[imgs[i]['width'],imgs[i]['height']] for i in prior_ids+eval_ids})
json.dump(split, open(os.path.join(HERE,'split.json'),'w'))
for name,ids in [('prior',prior_ids),('eval',eval_ids)]:
    miss=[32-len(gt[i]) for i in ids]
    print(name,len(ids),"missing strata 0/1-3/>=4:",
          sum(m==0 for m in miss), sum(1<=m<=3 for m in miss), sum(m>=4 for m in miss),
          "mean GT teeth", sum(len(gt[i]) for i in ids)/len(ids))

# thread-local sessions for parallel range download
local=threading.local()
orig_fetch=F.fetch_range
def fetch_range_tl(start,end):
    if not hasattr(local,'s'):
        import requests; local.s=requests.Session()
    for attempt in range(4):
        try:
            r=local.s.get(F.URL, headers={"Range":f"bytes={start}-{end}"}, timeout=120)
            r.raise_for_status()
            if r.status_code!=206: raise RuntimeError(r.status_code)
            return r.content
        except Exception:
            if attempt==3: raise
F.fetch_range=fetch_range_tl

tasks=[]
for fn in split['prior']+split['eval']:
    tasks.append((f'training_data/quadrant_enumeration/xrays/{fn}',
                  os.path.join(HERE,'xrays',fn)))
todo=[t for t in tasks if not (os.path.exists(t[1]) and os.path.getsize(t[1])>0)]
print("to download",len(todo),"of",len(tasks),
      "comp MB", round(sum(F.entries[t[0]]['comp'] for t in todo)/1e6))
done=0
with ThreadPoolExecutor(max_workers=8) as ex:
    futs={ex.submit(F.extract,t[0],t[1]):t for t in todo}
    for fut in as_completed(futs):
        fut.result(); done+=1
        if done%50==0: print("downloaded",done,flush=True)
print("all images ready", len(tasks))
