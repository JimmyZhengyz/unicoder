"""Training guard v2. Standard library only at import. No credentials, outputs or prompts in the receipt."""
import os,hashlib,json,math
from pathlib import Path
LIMIT=1.e-6
LOW=1.e-4
TAU=.7688133376975521
SCHEMA='grpo-parity-2'
SHAPE=(128,16)
SIZE=2048
FIRST={'branch-z128':97,'branch-z160':129}
def demand(test,reason):
 if not test:raise ValueError(reason)
def getstep(d):
 return FIRST[d.parent.name]
def sha(b):return hashlib.sha256(b).hexdigest()
def encode(x):return json.dumps(x,allow_nan=False,ensure_ascii=True,separators=(',',':')).encode()
def write_once(p,x):
 # Make the entire file visible or leave the target absent. Small local numeric receipts only.
 import tempfile
 with tempfile.NamedTemporaryFile(dir=p.parent,prefix='.audit-',delete=False) as f:
  f.write(encode(x));f.flush();os.fsync(f.fileno())
 try:os.link(f.name,p)
 finally:Path(f.name).unlink(missing_ok=True)
def sticky(d,reason):
 try:
  with (d/'use-single').open('x')as f:print(reason,file=f)
 except FileExistsError:pass
def metric_ok(x):
 return type(x)in (float,int) and math.isfinite(x) and 0<=x<=LIMIT
def numeric_ok(info):
 try:
  return (info['schema']==SCHEMA and info['first']is True and info['devices']==4
    and info['rpc_ok']is True and len(info['live'])==4 and all(k is True for k in info['live'])
    and len(set(info['worker_pids']))==4 and info['returned']==info['n'] and 360<info['n']<=SIZE
    and len(info['min_free_in_clip_mib'])==8 and min(info['min_free_in_clip_mib'][:4])>=3072
    and math.isfinite(info['single_s']) and math.isfinite(info['parallel_s'])
    and 0<info['parallel_s']<info['single_s'] and info['parallel_s']<=150
    and type(info['identical'])is bool and info['identical']==(info['changed']==0)
    and 0<=info['changed']<=info['n'] and info['identical']==(info['clip_max_abs']==0)
    and metric_ok(info['clip_max_abs']) and metric_ok(info['weighted_max_abs'])
    and info['weighted_max_abs']==0.6*info['clip_max_abs'])
 except Exception:return False
REQUIRED=('raw_rank','raw_worst','clip_rank','weighted_rank','weighted_worst','same_injections',
          'post_rank','pre_adv_sign','post_adv_sign','observed_rewards','observed_advantage','observed_targets',
          'low_variance_ok','balanced_uid','coverage_ok')
def decision(info,step):
 try:
  g=info['group_proof']
  return (step in (97,129) and info['step']==step and numeric_ok(info)
   and g['groups']==128 and g['width']==16 and g['count']==SIZE and g['threshold']==TAU
   and g['low_std']==LOW and g['low_group_count']>=0
   and metric_ok(g['total_max_abs'])and metric_ok(g['fp32_max_abs'])
   and metric_ok(g['post_max_abs'])and all(g[k]is True for k in REQUIRED)
   and info['first_step_used']=='single'and len(info['probe_sha'])==64 and len(info['shadow_sha'])==64)
 except Exception:return False
def parity_ok(info,step,d):
 # A boolean on disk by itself never authorizes parallel execution.
 try:
  return (not (d/'use-single').exists() and getstep(d)==step and info.get('parity_ok')is True
    and info['single_fallback']is False and decision(info,step)
    and sha((d/'probe-numeric.json').read_bytes())==info['probe_sha']
    and sha((d/'shadow-scores.json').read_bytes())==info['shadow_sha'])
 except Exception:return False
def check_receipt(d):
 try:return parity_ok(json.loads((d/'cross-check.json').read_bytes()),getstep(d),d)
 except Exception:return False
def shadow(scores,positions,clips,weights):
 """Called by the reward worker after frozen v2c has computed its exact totals."""
 if not hasattr(clips,'receipt_dir'):return
 d=clips.receipt_dir
 try:
  demand(tuple(weights)==(.05,.60,.35,0.),'unrecognized weights')
  probe=(d/'probe-numeric.json').read_bytes();c=json.loads(probe)
  demand(c['reference']==list(clips) and c['info']['step']==getstep(d),'reference mismatch')
  demand(len(scores)==SIZE and len(positions)==len(clips)==len(c['parallel']),'size')
  demand(list(positions)==[i for i,v in enumerate(scores)if v['execution']>0.],'coverage')
  alt=[s['clip']for s in scores]
  for j,k in enumerate(positions):
   demand(scores[k]['clip']==clips[j],'clip assignment')
   alt[k]=c['parallel'][j]
  old=[v['overall'] for v in scores];new=[]
  for j,v in enumerate(scores):
   fixed=weights[0]*v['execution'];a=weights[2]*v['attribute']
   demand(fixed+weights[1]*v['clip']+a==old[j],'weighted arithmetic differs')
   new.append(fixed+weights[1]*alt[j]+a)
  write_once(d/'shadow-scores.json',dict(step=getstep(d),probe_sha=sha(probe),idx=positions,reference=old,parallel=new))
 except Exception as e:sticky(d,'composite_'+type(e).__name__)
def evaluate(probe,shadow,original,permutation,batch,grpo,selector):
 # Never operates in-place on training data. Use original kernels and actual within-group summation order.
 import torch
 a=probe['info'];pos=shadow['idx'];r=probe['reference'];p=probe['parallel']
 demand(len(r)==len(p)==len(pos)==a['n'] and pos==sorted(set(pos)) and 0<=pos[0]<=pos[-1]<SIZE,'coverage')
 for k,v in [('ref_sha',r),('parallel_sha',p)]:
  demand(a[k]==sha(json.dumps(v).encode()),'array sha')
 diffs=[abs(u-v)for u,v in zip(r,p)]
 demand(a['changed']==sum(t>0 for t in diffs) and a['clip_max_abs']==max(diffs),'numeric archive')
 def arr(x):
  z=torch.tensor(x,dtype=torch.float64).reshape(*SHAPE)
  demand(z.isfinite().all().item()and z.min().item()>=0 and z.max().item()<=1.00001,'nonfinite')
  return z
 old64,new64=arr(shadow['reference']),arr(shadow['parallel'])
 old,new=old64.float(),new64.float()
 rates=[[],[]]
 for i,h in enumerate([r,p]):
  blank=[0.]*SIZE
  for at,v in zip(pos,h):blank[at]=v
  rates[i]=arr(blank)
 demand(((new64-old64)-.6*(rates[1]-rates[0])).abs().max().item()<2.e-15,'weight mapping')
 demand(torch.equal(old,torch.as_tensor(original,dtype=torch.float32).reshape(*SHAPE)),'observed group input')
 idx=permutation.detach().cpu().long()
 demand(idx.shape==(SIZE,)and torch.equal(idx.sort().values,torch.arange(SIZE)),'reorder')
 uid=batch.non_tensor_batch['uid'];inv=idx.argsort().tolist()
 groups=[list({uid[inv[i]]for i in range(j,j+16)})for j in range(0,SIZE,16)]
 demand(all(len(v)==1 for v in groups)and len({v[0] for v in groups})==128,'uid mismatch')
 def rank(u,v):
  return torch.equal((u.unsqueeze(-1)-u.unsqueeze(-2)).sign(),(v.unsqueeze(-1)-v.unsqueeze(-2)).sign())
 def maxdiff(u,v):return float((u-v).abs().max().item())
 def rg(w):
  selected=selector(w,'threshold',TAU,'worst')
  mask=torch.zeros_like(w,dtype=torch.bool)
  for j,k in selected:mask[j,k]=True
  z=w.clone();z[mask]=1.
  return z,mask
 oldpost,om=rg(old);newpost,nm=rg(new)
 def reorder(x):return x.flatten()[idx]
 def calc(x):
  tx=reorder(x).view(SIZE,1).clone()
  return grpo(tx,torch.ones_like(tx),uid)[0][:,0].cpu()
 before,altbefore,actual,other=map(calc,(old,new,oldpost,newpost))
 def see(key):return batch.batch[key].detach().cpu()
 observed=see('advantages');valid=see('response_mask').bool()
 demand(0<valid.shape[1]and bool(valid[:,0].all())and torch.isfinite(observed).all().item(),'mask')
 # Verify every valid and padded token against the real first step.
 actual_adv=torch.equal(observed,actual[:,None]*valid)
 checks={};low_any=torch.zeros(SHAPE[0],dtype=torch.bool)
 for tag,a0,b0 in [('raw',old,new),('post',oldpost,newpost)]:
  low=(a0.std(1)<=LOW)|(b0.std(1)<=LOW)
  suspicious=(a0.std(1)<=.01)|(b0.std(1)<=.01)
  low_any |= low
  checks[tag]=dict(low=int(low.sum()),near=int(suspicious.sum()),exact=torch.equal(a0[low],b0[low]),
    std_min=float(a0.std(1).min()),near_max_abs=maxdiff(a0[suspicious],b0[suspicious]) if suspicious.any()else 0.)
 return dict(count=SIZE,groups=128,width=16,coverage_ok=True,balanced_uid=True,threshold=TAU,
   total_max_abs=maxdiff(old64,new64),fp32_max_abs=maxdiff(old,new),post_max_abs=maxdiff(oldpost,newpost),
   raw_rank=rank(old64,new64),raw_worst=torch.equal(old64.argmin(1),new64.argmin(1)),
   clip_rank=rank(*rates),weighted_rank=rank(old,new),weighted_worst=torch.equal(old.argmin(1),new.argmin(1)),
   same_injections=torch.equal(om,nm),injections=[int(om.sum()),int(nm.sum())],
   post_rank=rank(oldpost,newpost),pre_adv_sign=torch.equal(before.sign(),altbefore.sign()),
   post_adv_sign=torch.equal(actual.sign(),other.sign()),max_adv_delta=maxdiff(actual,other),
   observed_rewards=all(torch.equal(see(k).sum(-1),reorder(oldpost))for k in ('token_level_scores','token_level_rewards')),
   observed_targets=torch.equal(see('is_reference').bool(),reorder(om)),observed_advantage=actual_adv,
   low_std=LOW,low_group_count=int(low_any.sum()),low_variance_ok=all(w['exact'] for w in checks.values()),std_checks=checks)
def finish_proof(step,observed,permutation,batch,grpo,selector):
 d=Path(os.environ['C48_MONITOR'])
 if step!=getstep(d):return
 info=dict(schema=SCHEMA,step=step,parity_ok=False,single_fallback=True)
 try:
  raw=(d/'probe-numeric.json').read_bytes();probe=json.loads(raw);info.update(probe['info'])
  demand(step==info['step']and info['schema']==SCHEMA,'stale')
  info['probe_sha']=sha(raw)
  nums=(d/'shadow-scores.json').read_bytes();shadow=json.loads(nums)
  demand(shadow['probe_sha']==sha(raw) and shadow['step']==step,'mismatch')
  info['shadow_sha']=sha(nums)
  original=[[t['r']for t in row['original']]for row in observed[0]]
  info['group_proof']=evaluate(probe,shadow,original,permutation,batch,grpo,selector)
  info['parity_ok']=bool(decision(info,step)and not (d/'use-single').exists())
 except Exception as exc:
  info.update(parity_ok=False,failure_type=type(exc).__name__)
 if not info['parity_ok']:sticky(d,'incomplete/failed numeric, group or timing checks')
 info['single_fallback']=not info['parity_ok']
 try:write_once(d/'cross-check.json',info)
 except Exception:sticky(d,'proof commit failed')
 if not check_receipt(d):sticky(d,'no validated receipt')

