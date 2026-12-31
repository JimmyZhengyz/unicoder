"""Optional parallel route. Each target object stays on one worker. Keeps original index order. Disabled by default."""
import os,collections
from concurrent.futures import ThreadPoolExecutor
def dispatch_clip(self,pairs):
 count=int(os.getenv("UC_CLIP_PARALLEL","1"))
 if count not in (1,2,4) or count>len(self.workers):raise ValueError("unexpected CLIP worker count")
 if count==1 or not pairs:return self.workers[0].compute_clip_batch(pairs)
 groups=collections.defaultdict(list)
 for i,x in enumerate(pairs):groups[id(x[1])].append(i)
 load=[0]*count;slots=[[] for _ in load]
 for ids in groups.values():
  rank=min(range(count),key=lambda k:(load[k],k))
  load[rank]+=len(ids)+1
  slots[rank].extend(ids)
 def compute(k):
  block=slots[k]
  if not block:return []
  seq=self.workers[k].compute_clip_batch([pairs[i] for i in block])
  if len(seq)!=len(block):raise RuntimeError("incomplete CLIP responses")
  return list(zip(block,seq))
 ans=[None]*len(pairs)
 with ThreadPoolExecutor(max_workers=count) as pool:
  for z in pool.map(compute,range(count)):
   for i,v in z:
    if ans[i] is not None:raise RuntimeError("duplicate pair")
    ans[i]=v
 if any(q is None for q in ans):raise RuntimeError("missing pair")
 return ans
