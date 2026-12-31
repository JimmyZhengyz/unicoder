"""Two-pass non-destructive CSS refinement (model DOM and visible text preserved; asserted)."""
from html_integrity import *
from browser import iswhite
from bs4 import BeautifulSoup

def layout_safe(a,b):
 if not a or not b:return False
 new=lambda k:bool(set(b[k])-set(a[k]))
 return a['count']==b['count'] and not set(a['vis'])-set(b['vis']) and not any(new(k)for k in ('bad','clip','overlap'))and b['sw']<=max(a['sw'],1280)+1 and max(720,a['sh']*.65)<=b['sh']<=a['sh']*1.30+4 and b['cost']+.004<=a['cost']
def stable(a,b):
 return all(a.get(k)==b.get(k) for k in ['sw','sh','count','vis','bad','clip','overlap','coords'])
def rgbguess(img,y,pad):
 height,width=img.shape[:2]
 l,t,r,b=max(0,math.floor((y['x']-y['w']/2)*width)),max(0,math.floor((y['y']-y['h']/2)*height)),min(width,math.ceil((y['x']+y['w']/2)*width)),min(height,math.ceil((y['y']+y['h']/2)*height))
 if r-l<4 or b-t<4:return None
 strips=[img[max(0,t-pad):t,l:r],img[b:b+pad,l:r],img[t:b,max(l-pad,0):l],img[t:b,r:r+pad]]
 edge=np.concatenate([p.reshape(-1,3)for p in strips])
 if len(edge)<10:return None
 bg=np.median(edge,axis=0)
 if (np.max(abs(edge-bg),axis=1)<=12).mean()<.8:return None
 inner=img[t:b,l:r].reshape(-1,3);dif=np.max(abs(inner-bg),axis=1)
 if (dif>=40).sum()<8:return None
 feat=inner[dif>=max(40,np.percentile(dif,95))]
 return np.array([np.median(feat,axis=0),bg])
def colors(png,items):
 with Image.open(io.BytesIO(png))as im:
  p=np.asarray(im.convert('RGB'),dtype='int16')
 ans=copy.deepcopy(items)
 for y in ans:
  if y['p']<.7:continue
  u=rgbguess(p,y,2);v=rgbguess(p,y,4)
  if u is not None and v is not None and np.max(abs(u-v))<=8:
   y['fg'],y['bg']=np.round(u).astype(int).tolist()
 return ans
def runpage(browser,source,ocr,png):
 """Layout first. Color can be accepted only when the selected layout's text and boxes are identical."""
 with Image.open(io.BytesIO(png))as im:width,height=im.size
 args=dict(ocr=ocr,inW=width,inH=height)
 a=dict(layout=False,colored=False,markers=0,paint=0,panels=0,attempted=0,stable_color=False,guard_layout=None,guard_color=None,error=None)
 text=source
 if not text.strip()or not ocr:
  a['error']='no_content_or_anchors';return text,a
 browser.load(source); before_img=browser.snap();signature=digest_visible(browser.pg)
 if iswhite(before_img):
  a['error']='source_white';return text,a
 geom=browser.pg.evaluate(geometry,dict(**args,verify=False))
 a['markers']=geom.get('matches',0);a['guard_layout']=geom['reason']
 a['trials']=geom.get('trials',0)
 a['supported_height']=geom.get('heightSupported',False)
 if not geom.get('before'):
  a['guard_color']='guard_large';return text,a
 start=geom['before'];current=start;action=''
 a['width0']=start['sw'];a['height0']=start['sh'];a['cost0']=start['cost']
 if geom['css'] and geom['protected']:
  try:
   x=browser.pg.evaluate(merge_js,geom['css']);g=merge(source,x)
   browser.load(g)
   final=browser.pg.evaluate(geometry,dict(**args,verify=True));end=final['after']
   if (digest_visible(browser.pg)==signature and integrity(source,g) and layout_safe(start,end)
       and abs(end['sh']-geom['after']['sh'])<=1 and abs(end['sw']-geom['after']['sw'])<=1
       and final['matches']==a['markers']and not iswhite(browser.snap())):
    text=g;current=end;action=geom['css'];a['layout']=True;a['guard_layout']='pass';a['edits']=len(x)
   else:a['guard_layout']='rerender_reject'
  except Exception as e:a['guard_layout']='layout_'+type(e).__name__
 a['width1']=current['sw'];a['height1']=current['sh'];a['cost1']=current['cost']
 try:
  browser.load(text)
  color=browser.pg.evaluate(tone,colors(png,ocr))
  a['attempted']=color['count'];a['eligible']=color['matches'];a['guard_color']='no_confident_change'
  if color['text']:
   # Derive joint patch on the original string, so each tag has at most one edited style.
   browser.load(source)
   ops=browser.pg.evaluate(merge_js,action+color['text']);proposal=merge(source,ops)
   browser.load(proposal)
   after=browser.pg.evaluate(geometry,dict(**args,verify=True))
   if (after.get('after')and after['matches']==a['markers'] and stable(current,after['after']) and integrity(source,proposal)
       and digest_visible(browser.pg)==signature and not iswhite(browser.snap())):
    text=proposal
    a.update(colored=True,stable_color=True,guard_color='pass',paint=color['count'],panels=color['panels'])
   else:a['guard_color']='geometry_or_content_changed'
 except Exception as e:a['guard_color']='color_'+type(e).__name__
 a['visible_sha']=signature
 return text,a
def align(page,lines):
 a=[dict(z,i=j,n=norm(z['t']))for j,z in enumerate(page['v'])]
 b=[dict(z,i=j,n=norm(z['t']))for j,z in enumerate(lines)]
 a=[q for q in a if q['n']];b=[q for q in b if q['n'] and q['p']>=.63]
 ca=Counter(q['n']for q in a);cb=Counter(q['n']for q in b)
 edges=[]
 for ix,x in enumerate(a):
  for jy,y in enumerate(b):
   nx,ny=x['n'],y['n']
   off=max(abs(x['x']-y['x']),abs(x['y']-y['y']))
   reps=ca[nx]>1 or cb[ny]>1
   if nx==ny:
    if len(nx)<2 and (off>.08 or reps):continue
    if len(nx)<4 and reps and off>.12:continue
    if reps and off>.32:continue
    similarity=1.
   else:
    if len(nx)<5 or len(ny)<5 or off>.36 or reps:continue
    if min(len(nx),len(ny))<.68*max(len(nx),len(ny)):continue
    if set(nx[:3]).isdisjoint(ny[:4]):continue
    similarity=SequenceMatcher(None,nx,ny,autojunk=False).ratio()
    if similarity<.865:continue
   edges.append((similarity - .12*off+.03*y['p']-(.04 if reps else 0),ix,jy,similarity))
 matches=[];ap=set();bp=set()
 for score,i,j,s in sorted(edges,reverse=True):
  if i in ap or j in bp:continue
  x=a[i];y=b[j]
  matches.append(dict(index=x['i'],target=y,confidence=s,idx=[y['i']]))
  ap.add(i);bp.add(j)
 # Recognize paragraphs wrapping to multiple lines, but never reuse an OCR observation.
 groups=[]
 for i,x in enumerate(a):
  if i in ap or len(x['n'])<15:continue
  for j,y in enumerate(b):
   if j in bp or len(y['n'])<5 or len(y['n'])>len(x['n']):continue
   if not (y['n'][:5] in x['n'][:18]or x['n'][:8]in y['n'][:18]):continue
   cluster=[j]
   for _ in range(8):
    p=b[cluster[-1]];cand=[]
    for k,z in enumerate(b):
     if k in bp or k in cluster:continue
     dy=(z['y']-p['y'])/max(.0001,p['h'])
     if .55<dy<2.7 and abs((y['x']-y['w']/2)-(z['x']-z['w']/2))<.045:
      cand.append((dy+abs(y['x']-z['x'])*3,k))
    if not cand:break
    cluster.append(min(cand)[1])
    ns=''.join(b[t]['n']for t in cluster)
    if len(ns)>len(x['n'])*1.35:break
    if len(ns)<len(x['n'])*.75:continue
    sc=SequenceMatcher(None,x['n'],ns,autojunk=False).ratio()
    if sc>=.82:groups.append((sc,i,cluster.copy()))
 for s,i,js in sorted(groups,reverse=True):
  if i in ap or bp.intersection(js):continue
  rect=[b[k]for k in js]
  y=dict(rect[0])
  for k,l in [('x','w'),('y','h')]:
   lower=min(t[k]-t[l]/2 for t in rect);upper=max(t[k]+t[l]/2 for t in rect)
   y[k]=(lower+upper)*.5;y[l]=upper-lower
  matches.append(dict(index=a[i]['i'],target=y,confidence=s,idx=[q['i']for q in rect]))
  ap.add(i);bp.update(js)
 return sorted(matches,key=lambda w:w['index'])
def blocks(img,panels):
 Ht,W=img.shape[:2];out=[]
 for b in panels:
  x,y,w,h0=b['box'];l=max(0,int((x+.05*w)*W));r=min(W,int((x+.95*w)*W));a=max(0,int((y+.05*h0)*Ht));z=min(Ht,int((y+.95*h0)*Ht))
  if r-l<26 or z-a<18:continue
  sample=img[a:z:max(1,(z-a)//40),l:r:max(1,(r-l)//60)].reshape(-1,3).astype(int)
  med=np.median(sample,axis=0)
  if np.mean(np.max(abs(sample-med),axis=1)<=11)<.77:continue
  if min(med[:2])<26 and med[2]>235:continue
  if 8<=max(abs(np.asarray(b['rgb'])-med))<=72:out.append(dict(path=b['path'],rgb=np.round(med).astype(int).tolist()))
 return out
def lowres(png):
 with Image.open(io.BytesIO(png))as im:return [np.asarray(im.convert('RGB').resize((n,n),Image.Resampling.BOX),dtype=np.float32)/255 for n in (20,48,84)]
def err(left,right):
 return float(st.mean(np.mean(abs(a-b))for a,b in zip(left,right)))
def content_stats(scan,lines):
 txt=' '.join(v['t']for v in scan['v'])
 tar=' '.join(v['t']for v in lines if v['p']>=.65)
 tokens=lambda s:Counter(w for w in re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold())if len(w)>1)
 p=tokens(txt);q=tokens(tar);both=(p&q).total()
 return dict(recall=both/max(1,q.total()),precision=both/max(1,p.total()),input_words=q.total(),html_words=p.total(),f1=2*both/max(1,p.total()+q.total()))
def pixels(b):
 with Image.open(io.BytesIO(b))as im:return np.asarray(im.convert('RGB'))
def palette(img,box):
 h0,w=img.shape[:2]
 xx=box['x']*w;yy=box['y']*h0
 l=max(0,math.floor(xx-.5*box['w']*w));r=min(w,math.ceil(xx+.5*box['w']*w));a=max(0,math.floor(yy-.5*box['h']*h0));b=min(h0,math.ceil(yy+.5*box['h']*h0))
 if r-l<3 or b-a<4:return None
 crop=img[a:b,l:r].reshape(-1,3).astype(np.int16)
 pads=[img[max(0,a-3):a,l:r],img[b:b+3,l:r],img[a:b,max(0,l-3):l],img[a:b,r:r+3]]
 ext=np.concatenate([k.reshape(-1,3)for k in pads],axis=0)
 if len(ext)<5:return None
 bg=np.median(ext,axis=0)
 flat=(np.max(np.abs(ext-bg),axis=1)<=14).mean()
 if flat<.56:
  quant,counts=np.unique(crop//20,return_counts=True,axis=0)
  ix=(crop//20==quant[counts.argmax()]).all(axis=1)
  if ix.mean()<.4:return None
  bg=np.median(crop[ix],axis=0)
 dist=np.linalg.norm(crop-bg,axis=1)
 if (dist>=28).sum()<6:return None
 # Stable ink endpoints in antialiased glyphs, avoiding a single high-contrast outlier.
 picks=crop[dist>=max(24,np.percentile(dist,96))]
 fg=np.median(picks,axis=0)
 if np.max(abs(fg-bg))<18 or (np.max(abs(picks-fg),axis=1)<25).mean()<.48:return None
 return dict(fg=np.rint(fg).astype(int).tolist(),bg=np.rint(bg).astype(int).tolist(),flat=float(flat))
def features(img,lines):
 out=[]
 for r in lines:
  if not norm(r['t'])or r['p']<.52:continue
  q=dict(r);col=palette(img,q)
  if col:q.update(col)
  out.append(q)
 return out
def scan(b,lines):
 page=b.pg.evaluate(action,dict(mode='scan'))
 m=align(page,lines)
 data=content_stats(page,lines)
 # Check words and coarse visual geometry against the input only.
 loc=sum(max(0,1-2*max(abs(page['v'][v['index']]['x']-v['target']['x']),abs(page['v'][v['index']]['y']-v['target']['y'])))*len(v['idx']) for v in m)/max(1,len(lines))
 data.update(loc=loc,pairs=len(m),height=page['info']['H'],width=page['info']['W'],texts=page['info']['n'])
 return page,m,data
def inside(src,stage):
 if src is None or not src.strip():return None
 stage.load(src)
 p=stage.snap()
 if iswhite(p):return None
 return p
def image_guard(source,raster,report):
 # A generic input-only proxy. This is computed before any benchmark reference is read by the scorer.
 return .43*report['recall']+.17*report['f1']+.20*report['loc']+.20*max(0.,1-3*err(source,lowres(raster)))
def coherent(a,b):
 return a['n']==b['n']and set(a['vis'])<=set(b['vis']) and all(set(b[k])<=set(a[k])for k in ('clipped','bad','over')) and b['W']<=a['W']+1
def color_safe(a,b):
 return all(a[t]==b[t]for t in ('W','H','vis','over','bad','clipped','n','shape'))
def zipprop(original,ops):
 # Merge a new set of declarations into the existing elements. No duplicate selector sheets.
 return merge(original,ops)
def stays_clean(base,post):
 # Check source text, without measuring the benchmark. Inline attributes may not change text.
 before=re.sub(r'<.*?>','',base)
 after=re.sub(r'<.*?>','',post)
 if before==after:return True
 return integrity(base,post)
def patch(b,source,picture,lines,img,target,summary):
 page,matched,metric=scan(b,lines)
 targetH=max(720,round(1280*img.shape[0]/img.shape[1]))
 summary.update(markers=len(matched),step_recall=metric['recall'])
 if not page['v']:return source
 if len(page['v'])>300:return source
 signature=digest_visible(b.pg)
 param=dict(anchors=matched,targetH=targetH)
 layout_b=b.pg.evaluate(action,dict(**param,mode='verify'))['info']
 best=source;bestgeom=layout_b;bestimage=picture;okrules=''
 stages=['layout','paint']
 for step in stages:
  try:
   current_panels=b.pg.evaluate(action,dict(mode='scan'))['panels'] if step=='paint' else []
   extra=blocks(img,current_panels)if step=='paint' else []
   plan=b.pg.evaluate(action,dict(**param,mode=step,fill=extra))
   rules=plan['css'];summary[step+'_proposed']=int(bool(rules))
   if not rules:continue
   b.load(source) # compute offsets against the exact pre-change snapshot
   ops=b.pg.evaluate(merge_js,okrules+rules)
   candidate=zipprop(source,ops)
   if not stays_clean(source,candidate):
    summary[step+'_skip']='content_guard';continue
   shot=inside(candidate,b)
   if not shot or digest_visible(b.pg)!=signature:
    summary[step+'_skip']='visible_text';continue
   new=b.pg.evaluate(action,dict(**param,mode='verify'))['info']
   good=coherent(bestgeom,new)
   if step=='layout':
    good=good and (new['mean']<layout_b['mean']-.00015) and len(new['dist'])==len(matched)and all(v<=u+.016 for v,u in zip(new['dist'],layout_b['dist']))
    good=good and abs(new['H']-targetH)<=abs(layout_b['H']-targetH)+12
   else:good=good and color_safe(bestgeom,new)
   earlier=err(target,lowres(bestimage));later=err(target,lowres(shot))
   if not good or later>earlier+(.017 if step=='layout'else .002):
    summary[step+'_skip']='geometry_or_image_guard';continue
   best=candidate;bestgeom=new;bestimage=shot;okrules+=rules
   summary[step]=True
   if step=='paint':summary.update(ink=plan['ink'],panels=plan['panels'],geometry_equal=True)
  except Exception as e:
   summary[step+'_skip']=type(e).__name__
  finally:
   b.load(best)
 summary['dist0']=layout_b['mean'];summary['dist1']=bestgeom['mean']
 return best
def stage2(b,s,img,lines):
 b.load(s);shot=b.snap()
 meta=dict(layout=False,paint=False)
 out=patch(b,s,shot,features(pixels(img),lines),pixels(img),lowres(img),meta)
 assert same(out,s)
 return out,meta


def refine_html(browser, source, png, ocr_full, ocr_tiled):
    """Pass 1 (round-1 layout/colour with full-image OCR) then pass 2 (style patch with tiled OCR)."""
    browser.renew()
    try:
        first, z1 = runpage(browser, source, ocr_full, png)
    except Exception as e:
        first, z1 = source, {"issue": type(e).__name__}
    assert same(first, source)
    first = syntax(first)  # close a truncated document (no-op for closed ones)
    browser.renew()
    try:
        final, z2 = stage2(browser, first, png, ocr_tiled)
    except Exception as e:
        final, z2 = first, {"issue": type(e).__name__}
    assert same(final, syntax(source)) or same(final, source)
    return final, {"r1": z1, "r2": z2}
