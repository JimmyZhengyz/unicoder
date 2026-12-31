"""C48: equivalent indexed CLIP with a one-batch numerical cross-check and sticky single-device fallback."""
import os,math,time,json,subprocess,threading,hashlib,queue,datetime
from pathlib import Path
from .dispatch_clip import dispatch_clip
from . import parity_contract as contract
class SingleWithReceipt(list):
 def __init__(self,scores,d):
  super().__init__(scores)
  self.receipt_dir=d
def witnessed(d):
 try:
  track=d/('step'+str(contract.getstep(d))+'.json')
  r=json.loads(track.read_bytes())
  return (r['valid']is True and r['fallback']is False and r['step']==contract.getstep(d)
    and r['observations']>0 and min(r['min_free_mib'])>=1024
    and r['clip']==json.loads((d/'cross-check.json').read_bytes()) and contract.check_receipt(d))
 except Exception:return False
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def memory():
 text=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total','--format=csv,noheader,nounits'],timeout=7,text=True)
 return [list(map(int,row.split(','))) for row in text.splitlines() if row.strip()]
def fallback(d,reason):
 try:
  with (d/'use-single').open('x') as f:print(reason,stamp(),file=f)
 except FileExistsError:pass
def valid(x,n):
 if len(x)!=n or any(not math.isfinite(float(v)) or v<0. or v>1.00001 for v in x):raise ValueError("nonfinite or out-of-bounds CLIP values")
def single(self,pairs):
 v=self.workers[0].compute_clip_batch(pairs)
 valid(v,len(pairs));return v
def checked_dispatch(self,pairs):
 if not pairs:return []
 d=Path(os.environ['C48_MONITOR'])
 if (d/'use-single').exists() or os.getenv('UC_CLIP_PARALLEL','1')=='1':return single(self,pairs)
 if os.getenv('UC_CLIP_PARALLEL')!='4' or d.parent.name not in contract.FIRST:
  fallback(d,'unknown stage/devices');return single(self,pairs)
 first=not (d/'cross-check.json').exists()
 if first and (len(pairs)<=360 or (d/'probe-numeric.json').exists()):
  fallback(d,'incomplete or repeated probe');return single(self,pairs)
 if not first and not witnessed(d):
  fallback(d,'need group proof and independent step telemetry');return single(self,pairs)
 if first and len({id(t)for _,t in pairs})<4:
  fallback(d,'insufficient nonempty sharding groups');return single(self,pairs)
 info=dict(schema=contract.SCHEMA,step=contract.getstep(d)if first else None,begin=stamp(),time=time.time(),n=len(pairs),first=first,devices=4)
 dest=queue.Queue(1)
 def run():
  try:dest.put((True,dispatch_clip(self,pairs)))
  except Exception as e:dest.put((False,type(e).__name__))
 monitor=[];begin=time.monotonic();parallel=None
 try:
  m=memory()
  if len(m)!=8 or any(total-used<7500 for i,used,total in m if i<4):raise MemoryError('pre-clip')
  monitor.append(m)
  bg=threading.Thread(target=run,daemon=True);bg.start()
  while True:
   try:
    ok,result=dest.get(timeout=2)
    if not ok:raise RuntimeError('worker_error_'+result)
    parallel=result
    break
   except queue.Empty:
    if time.monotonic()-begin>150:raise TimeoutError('CLIP RPC time budget')
    m=memory();monitor.append(m)
    if any(total-used<3072 for i,used,total in m if i<4):raise MemoryError('clip pressure')
  info.update(parallel_s=time.monotonic()-begin,returned=len(parallel),rpc_ok=True)
  valid(parallel,len(pairs))
  if len({w.gpu_device for w in self.workers[:4]})!=4:raise ValueError('device mapping')
  info['worker_pids']=[int(w._proc.pid) for w in self.workers[:4]]
  info['live']=[w._proc.poll() is None for w in self.workers[:4]]
  if not all(info['live']):raise RuntimeError('worker no longer alive')
 except Exception as exc:
  reason=type(exc).__name__
  info.update(rpc_ok=False,reason=reason,elapsed_to_fail=time.monotonic()-begin)
  fallback(d,reason)
  # Stop only the private, owned time-shared CLIP helpers for this reward actor.
  # The policy, trainer, Ray workers and any other jobs are never targeted.
  if 'bg' in locals():
   for w in self.workers:
    proc=getattr(w,'_proc',None)
    if proc is not None and proc.poll() is None:
     try:proc.terminate();proc.wait(timeout=8)
     except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
     except ProcessLookupError:pass
   bg.join(10)
  from .local_attribute_extractor import TimeSharedGPUWorker
  self.workers=[TimeSharedGPUWorker(w.gpu_device,w.clip_model_path,w.attr_model_path,w.attr_batch_size,w.clip_batch_size) for w in self.workers]
  parallel=None
 info['peak_in_clip_mib']=[max(v[j][1] for v in monitor) for j in range(8)] if monitor else []
 info['min_free_in_clip_mib']=[min(v[j][2]-v[j][1] for v in monitor) for j in range(8)] if monitor else []
 if first or parallel is None:
  start=time.monotonic();reference=single(self,pairs)
  info['single_s']=time.monotonic()-start
  if parallel is not None:
   diff=[abs(float(v)-float(q)) for v,q in zip(parallel,reference,strict=True)]
   info['clip_max_abs']=max(diff);info['weighted_max_abs']=.6*max(diff);info['changed']=sum(z!=0 for z in diff)
   info['ref_sha']=hashlib.sha256(json.dumps(reference).encode()).hexdigest()
   info['parallel_sha']=hashlib.sha256(json.dumps(parallel).encode()).hexdigest()
   info['identical']=parallel==reference
  info.update(first_step_used='single',finished=stamp(),elapsed=time.monotonic()-begin)
  if not contract.numeric_ok(info):fallback(d,'no speedup, error bound, device or RPC')
  if first:
   try:
    contract.write_once(d/'probe-numeric.json',dict(info=info,reference=list(reference),parallel=parallel))
   except Exception:fallback(d,'probe persistence')
  actual=SingleWithReceipt(reference,d)if first and parallel is not None else reference
 else:actual=parallel if not (d/'use-single').exists()else single(self,pairs)
 info.update(single_fallback=(d/'use-single').exists(),finished=stamp(),elapsed=time.monotonic()-begin,
             decision='pending_group_proof'if first else 'single'if (d/'use-single').exists()else 'parallel')
 with (d/'calls.jsonl').open('a')as f:print(json.dumps(info),file=f,flush=True)
 return actual
