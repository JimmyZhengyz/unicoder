"""macOS Vision (CPU) OCR plus the tiled second pass used for style anchoring."""
import sys, time, io
import ctypes as ct
from ctypes import c_bool as BO,c_long as LL,c_ulong as UU,c_void_p as PP,c_char_p as CP,c_double as DD,c_float as FF
from PIL import Image
import numpy as np
class Rect(ct.Structure):
 _fields_=[('x',DD),('y',DD),('w',DD),('h',DD)]
if sys.platform != 'darwin':
    raise RuntimeError('Apple Vision OCR requires macOS; supply a precomputed OCR JSON instead (see cli.py ocr).')
objc=ct.CDLL('/usr/lib/libobjc.A.dylib')
vision=ct.CDLL('/System/Library/Frameworks/Vision.framework/Vision')
objc.objc_getClass.argtypes=(CP,);objc.objc_getClass.restype=PP
objc.sel_registerName.argtypes=(CP,);objc.sel_registerName.restype=PP
def obj(name):return objc.objc_getClass(name.encode())
def msg(target,sel,returns=PP,*args):
 s=objc.sel_registerName(sel.encode())
 func=ct.CFUNCTYPE(returns,PP,PP,*[k for k,v in args])(('objc_msgSend',objc))
 return func(target,s,*[v for k,v in args])
def array(item):return msg(obj('NSArray'),'arrayWithObject:',PP,(PP,item))
def text(x):return msg(obj('NSString'),'stringWithUTF8String:',PP,(CP,x.encode('utf8')))
def recognize(png):
 pool=msg(obj('NSAutoreleasePool'),'new')
 try:
  req=msg(obj('VNRecognizeTextRequest'),'new')
  msg(req,'setUsesCPUOnly:',None,(BO,True));msg(req,'setRecognitionLevel:',None,(LL,0))
  msg(req,'setRecognitionLanguages:',None,(PP,array(text('en-US'))))
  msg(req,'setUsesLanguageCorrection:',None,(BO,False))
  msg(req,'setMinimumTextHeight:',None,(FF,.006))
  d0=msg(obj('NSData'),'dataWithBytes:length:',PP,(CP,png),(UU,len(png)))
  opt=msg(obj('NSDictionary'),'dictionary')
  hand=msg(msg(obj('VNImageRequestHandler'),'alloc'),'initWithData:options:',PP,(PP,d0),(PP,opt))
  assert hand and req and msg(req,'usesCPUOnly',BO)
  success=msg(hand,'performRequests:error:',BO,(PP,array(req)),(PP,None))
  if not success:raise ValueError('Vision CPU failed')
  out=msg(req,'results');z=[]
  for j in range(msg(out,'count',UU)):
   ob=msg(out,'objectAtIndex:',PP,(UU,j))
   cand=msg(msg(ob,'topCandidates:',PP,(UU,1)),'firstObject')
   if not cand:continue
   st=msg(msg(cand,'string'),'UTF8String',CP).decode()
   rect=msg(ob,'boundingBox',Rect);c=msg(cand,'confidence',FF)
   z.append(dict(t=st,p=c,w=rect.w,h=rect.h,x=rect.x+rect.w*.5,y=1-rect.y-rect.h*.5))
  msg(hand,'release',None);msg(req,'release',None)
  return z
 finally:msg(pool,'drain',None)


from html_integrity import norm

def tiles(blob):
 with Image.open(io.BytesIO(blob))as im:
  im=im.convert('RGB')
 W,Ht=im.size
 cols=2;nr=max(1,math.ceil(Ht/680))
 items=[]
 for row in range(nr):
  a=round(row*Ht/nr);b=round((row+1)*Ht/nr)
  for col in range(cols):
   l=round(col*W/cols);r=round((col+1)*W/cols)
   x0=max(l-130,0);y0=max(a-68,0);x1=min(W,r+130);y1=min(Ht,b+68)
   im1=im.crop((x0,y0,x1,y1));s=io.BytesIO()
   im1.save(s,format='PNG',compress_level=1)
   for v in recognize(s.getvalue()):
    w,h0=v['w']*(x1-x0),v['h']*(y1-y0)
    x=x0+v['x']*(x1-x0);y=y0+v['y']*(y1-y0)
    if not (l<=x<r and a<=y<b):continue
    if (x0 and x-w/2<x0+4)or(x1<W and x+w/2>x1-4)or(y0 and y-h0/2<y0+3)or(y1<Ht and y+h0/2>y1-3):continue
    if v['p']<.65 or not norm(v['t']):continue
    items.append(dict(t=v['t'],p=v['p'],x=x/W,y=y/Ht,w=w/W,h=h0/Ht))
 return items
def overlap(a,b):
 w=max(0,min(a['x']+a['w']/2,b['x']+b['w']/2)-max(a['x']-a['w']/2,b['x']-b['w']/2))
 h0=max(0,min(a['y']+a['h']/2,b['y']+b['h']/2)-max(a['y']-a['h']/2,b['y']-b['h']/2))
 return w*h0/max(1e-10,min(a['w']*a['h'],b['w']*b['h']))
def combine(orig,new):
 lines=[v for v in orig if v['p']>=.50 and norm(v['t'])]
 for b in sorted(new,key=lambda q:(-q['p'],-len(q['t']),q['y'],q['x'])):
  if any(overlap(a,b)>.27 or (norm(a['t'])==norm(b['t'])and abs(a['x']-b['x'])<.018 and abs(a['y']-b['y'])<.008) for a in lines):continue
  lines.append(b)
 return sorted(lines,key=lambda a:(a['y'],a['x']))


def recognize_full_and_tiled(png):
    """Returns (full_lines, combined_lines): pass-1 anchors and pass-2 anchors (full-image OCR + tile OCR)."""
    full = recognize(png)
    try:
        extra = tiles(png)
    except Exception:
        extra = []
    return full, combine(full, extra)
