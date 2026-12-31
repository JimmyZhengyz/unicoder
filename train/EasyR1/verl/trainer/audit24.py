"""Observation-only audit, no edits to tensors, rollout records, scores or targets."""
from pathlib import Path
from collections import Counter,defaultdict,deque
from functools import lru_cache
import json,hashlib,os
from .svg_starts import flags
from .order24 import order,sha,planned
def active(tr):
 return planned(tr.global_step,int(os.environ["P24_ROLLOUT"]))
def syntax(t):
 t=t.strip()
 v=flags(t)
 return dict(first=v['first'],rect10=bool(v['rect10']),tail_repeat=len(t)>=2048 and t[-1024:] in t[-2048:-1],closed='</svg>' in t.lower(),path=v['path_any'])
def snap(tr,b,scores,met):
 a=b.batch['responses'].detach().cpu().numpy()
 n=b.batch['response_mask'].sum(-1).detach().cpu().tolist()
 r=scores.sum(-1).detach().cpu().tolist()
 ids=b.non_tensor_batch['sample_id']
 G=tr.config.worker.rollout.n
 expected=active(tr)
 entries=[];looks=defaultdict(deque)
 for j,(sid,_,dom) in enumerate(expected):
  assert ids[G*j]==sid and ids[G*j+G-1]==sid
  block=[]
  for k in range(j*G,j*G+G):
   detail=dict(idx=k%G,n=int(n[k]),r=float(r[k]),exec=int(met['execution'][k]),adv=None,ref=False)
   if dom=='svg':detail.update(syntax(tr.tokenizer.decode(a[k,:int(n[k])].tolist(),skip_special_tokens=True)))
   block.append(detail);looks[(sid,sha(a[k].tobytes()))].append(detail)
  entries.append(dict(index=j,sid_sha=sha(sid.encode()),domain=dom,original=block,reference=None))
 return entries,looks
def finish(tr,b,ctx):
 entries,looks=ctx;sidmap={}
 for i,(sid,_,_) in enumerate(active(tr)):sidmap[sid]=entries[i]
 a=b.batch['responses'].detach().cpu().numpy()
 mask=b.batch['response_mask'].detach().cpu()
 adv=b.batch['advantages'].detach().cpu()
 ref=b.batch['is_reference'].detach().cpu().tolist()
 for i,sid in enumerate(b.non_tensor_batch['sample_id']):
  group=sidmap[sid]
  if ref[i]:
   n=int(mask[i].sum().item());v=dict(n=n,r=1.0,ref=True)
   if group['domain']=='svg':v.update(syntax(tr.tokenizer.decode(a[i,:n].tolist(),skip_special_tokens=True)))
   group['reference']=v
  else:v=looks[(sid,sha(a[i].tobytes()))].popleft()
  v['adv']=float(adv[i,0].item())
 for g in entries:
  assert sum(i['adv'] is None for i in g['original'])==int(g['reference'] is not None)
 path=Path(os.environ['RUN_DIR'])/('groups-%02d.json'%tr.global_step)
 with path.open('x') as f:json.dump(dict(step=tr.global_step,entries=entries),f,separators=(',',':'))
 print('P24_AUDIT_OK',tr.global_step,len(entries),flush=True)
