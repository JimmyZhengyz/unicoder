"""Disabled by default. Parallelize only intact consecutive microbatches. No persistent GPU feature cache."""
import os,threading
from concurrent.futures import ThreadPoolExecutor
def ordered_shards(items,workers,batch):
 if not items:return []
 if not workers or batch<1:raise ValueError('No valid shard plan')
 size=min(len(workers),(len(items)+batch-1)//batch)
 assignments=[[] for _ in range(size)]
 for k,i in enumerate(range(0,len(items),batch)):
  assignments[k%size].append((i,items[i:i+batch]))
 def execute(k):
  job=assignments[k];x=[v for _,xs in job for v in xs]
  result=workers[k].extract_attributes_batch(x)
  if len(result)!=len(x):raise RuntimeError('length mismatch on attribute worker')
  out=[];j=0
  for i,part in job:out.append((i,result[j:j+len(part)]));j+=len(part)
  return out
 slots=[None]*len(items)
 with ThreadPoolExecutor(max_workers=size) as pool:
  for block in pool.map(execute,range(size)):
   for off,res in block:slots[off:off+len(res)]=res
 if any(v is None for v in slots):raise RuntimeError('incomplete shard merge')
 return slots
class ParallelFallback:
 def __init__(self,workers,batch):
  self.workers=workers;self.batch=batch
 def compute_clip_batch(self,pairs):
  from examples.reward_function.clip_guard import checked_dispatch as dispatch_clip
  return dispatch_clip(self,pairs)
 def extract_attributes_batch(self,items):return ordered_shards(items,self.workers,self.batch)
 def offload(self):
  for w in self.workers:w.offload()
 def close(self):
  for w in self.workers:w.close()
def shared_target_clip(ex,pairs,batch):
 import torch
 if not pairs:return []
 cache={};scores=[]
 ex._clip_model.to(ex.device)
 try:
  with torch.no_grad():
   for i in range(0,len(pairs),batch):
    chunk=pairs[i:i+batch];source=[g.convert('RGB') for g,t in chunk]
    new={}
    for _,t in chunk:
     if id(t) not in cache:new[id(t)]=t
    ordered=list(new)
    ims=source+[new[k].convert('RGB') for k in ordered]
    inputs=ex._clip_processor(images=ims,return_tensors='pt',padding=True)
    features=ex._clip_model.get_image_features(**{k:v.to(ex.device) for k,v in inputs.items()})
    if not isinstance(features,torch.Tensor):
     y=getattr(features,'image_embeds',None)
     features=y if y is not None else features.pooler_output
    features=features/features.norm(p=2,dim=-1,keepdim=True).clamp(min=1e-8)
    for j,key in enumerate(ordered):cache[key]=features[len(source)+j].clone()
    target=torch.stack([cache[id(t)] for _,t in chunk])
    sims=torch.cosine_similarity(features[:len(source)],target,dim=-1)
    scores.extend(max(0.,float(v)) for v in sims.detach().cpu().tolist())
  if len(scores)!=len(pairs):raise RuntimeError('CLIP output count mismatch')
  return scores
 finally:
  cache.clear()
  ex.offload_clip()
