"""Pure CLIP image reward. Missing or failed outputs are zeros. Image caches use only same-object identity within a single call."""
import torch
from PIL import Image
def views(im,mode):
 im=im.convert('RGB')
 w,h=im.size
 if mode=='grid':
  return [im]+[im.crop((j*w//2,i*h//2,(j+1)*w//2,(i+1)*h//2)) for i in range(2) for j in range(2)]
 if mode!='wide':raise ValueError(mode)
 if h==w:return [im]
 L=max(w,h);m=min(w,h);v=Image.new('RGB',(L,L),'white')
 v.paste(im,((L-w)//2,(L-h)//2));parts=[v]
 for off in (0,(L-m)//2,L-m):
  parts.append(im.crop((off,0,off+m,m) if w>h else (0,off,m,off+m)))
 return parts
def encode_batch(model,processor,ims,device):
 p=processor(images=ims,return_tensors='pt',padding=True)
 v=model.get_image_features(**{k:x.to(device) for k,x in p.items()})
 if not isinstance(v,torch.Tensor):
  y=getattr(v,'image_embeds',None);v=v.pooler_output if y is None else y
 return v/v.norm(p=2,dim=-1,keepdim=True).clamp(min=1e-8)
@torch.inference_mode()
def score(model,proc,pairs,device,mode,cache=True,batch=32,stats=None):
 if not pairs:return []
 # Equal tensor shapes for both encoders including the final chunk. The last padding features are discarded.
 acc=[];memo={};encoded=0;padded=0
 for offset in range(0,len(pairs),32):
  chunk=pairs[offset:offset+32];lookup=[];frames=[]
  for left,right in chunk:
   a=views(left,mode);s=len(frames);frames.extend(a)
   key=id(right)
   if not cache or key not in memo:
    b=views(right,mode)
    memo[key]=(len(frames),len(b));frames.extend(b)
   lookup.append((s,len(a),memo[key],key))
  xs=[];encoded+=len(frames)
  for j in range(0,len(frames),batch):
   x=frames[j:j+batch];n=len(x)
   if n<batch:x=x+[x[-1]]*(batch-n)
   xs.append(encode_batch(model,proc,x,device)[:n]);padded+=len(x)
  features=torch.cat(xs)
  def fetch(pair):
   if isinstance(pair,torch.Tensor):return pair
   i,n=pair;return features[i:i+n]
  def expand(a):
   if len(a)==1 and mode=='wide':return a.expand(4,-1)
   return a
  u=torch.stack([expand(features[pos:pos+n]) for pos,n,ix,key in lookup])
  v=torch.stack([expand(fetch(ix)) for pos,n,ix,key in lookup])
  sim=torch.cosine_similarity(u,v,dim=-1).clamp(min=0,max=1)
  acc.extend((.5*(sim[:,0]+sim[:,1:].mean(1))).float().cpu().tolist())
  if cache:
   for k,entry in list(memo.items()):
    if not isinstance(entry,torch.Tensor):memo[k]=fetch(entry).clone()
  else:memo.clear()
 if stats is not None:stats.update(view_frames=encoded,padded_frames=padded)
 assert len(acc)==len(pairs)
 return acc
