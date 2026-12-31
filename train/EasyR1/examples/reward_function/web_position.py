"""Per-side bounded Web facts only. Never use annotations from the other side to select text or anchor cuts."""
from pathlib import Path
from functools import lru_cache
import unicodedata,json,re,collections,hashlib,os,math
from examples.reward_function.symbolic_attributes import normalize_text
DOM_FACTS="() => {\n const W=innerWidth,H=innerHeight,items=[],texts=[],off=[],det=[];\n const normal=t=>t.replace(/\\s+/gu,' ').trim().slice(0,200);\n function opaque(n){\n  let c='rgb(255, 255, 255)';\n  for(let e=n;e&&e.nodeType===1;e=e.parentElement){\n   let color=getComputedStyle(e).backgroundColor;\n   if(color!=='transparent'&&!color.match(/^rgba\\(.*,\\s*0\\)$/)){c=color;break}\n  }\n  return c;\n }\n if(!document.body) return {items,off,texts,det,missingBody:true};\n for(let e of document.body.querySelectorAll('*')){\n  if(det.length>1536)break;\n  const s=getComputedStyle(e),r=e.getBoundingClientRect(),tag=e.tagName.toLowerCase();\n  if(!Number.isFinite(r.width+r.height)||r.width<2||r.height<2||s.display==='none'||s.visibility!=='visible'||Number(s.opacity)<.03||e.closest('[hidden],[aria-hidden=true]'))continue;\n  if(e.checkVisibility&&!e.checkVisibility({opacityProperty:true,visibilityProperty:true}))continue;\n  if(r.left>=W||r.right<=0||r.bottom<=0)continue;\n  let label=normal([...e.childNodes].filter(n=>n.nodeType===3).map(n=>n.textContent).join(' '));\n  const outside=r.top>=H;\n  if(label){if(outside)off.push(label);else texts.push(label)}\n  if(outside||e.closest('script,style,template'))continue;\n  const x1=Math.max(0,r.left),x2=Math.min(W,r.right),y1=Math.max(0,r.top),y2=Math.min(H,r.bottom)\n  if(x2-x1<2||y2-y1<2)continue;\n  const x=(x1+x2)*.5,y=(y1+y2)*.5;\n  const front=document.elementFromPoint(x,y);\n  if(front&&front!==e&&!front.contains(e)&&!e.contains(front))continue;\n  const anchor=['button','a','input','textarea','select','nav','aside','header','footer','table','section','article','img','label','h1','h2','h3','strong'].includes(tag);\n  const bg=opaque(e);\n  if(!anchor&&!label&&(s.backgroundColor==='rgba(0, 0, 0, 0)'||s.backgroundColor==='transparent'))continue;\n  let item={text:label,tag,color:s.color,bg,x:x/W,y:y/H,w:(x2-x1)/W,h:(y2-y1)/H,font:parseFloat(s.fontSize)||0};\n  if(!label && ['input','textarea'].includes(tag)) item.text=normal(e.placeholder||e.value||'');\n  det.push(item);\n  if(label||anchor)items.push(item);\n }\n return {items:items.slice(0,196),off:[...new Set(off)].slice(0,512),texts:[...new Set(texts)].slice(0,512),det:det.slice(0,256),page_height:document.documentElement.scrollHeight,viewport:[W,H]};\n}"
def norm(x):
 return ' '.join(unicodedata.normalize('NFKC',str(x or '')).casefold().replace('−','-').split())[:160]

def rgb(x):
 x=str(x)
 if x.startswith('#') and len(x)>=7:
  try:return tuple(int(x[j:j+2],16) for j in [1,3,5])
  except:return None
 a=re.findall(r'[\d.]+',x)
 if len(a)<3:return None
 return tuple(float(t) for t in a[:3])
def bucket(x,n):return max(0,min(n-1,int(x*n)))

def shade(c):
 v=rgb(c)
 if v is None:return 'none'
 return ''.join(str(bucket(x/256,5)) for x in v)

def stages(sets):
 for level in range(max(map(len,sets),default=0)):
  for section in sets:
   if level<len(section):yield section[level]

def below(view):
 return {normalize_text(v) for v in view['off'] if v.strip()}-{normalize_text(v) for v in view['texts'] if v.strip()}
def limited(x,n):
 return set(list(dict.fromkeys(x))[:min(n//4,16)])

def web_atoms(r):
 def weight(v):return (.02+v['w']*v['h'])**.45*(v['font']+6)**.5*math.log(2+len(v['text']))
 labels=set();items=[]
 for t in sorted(r['items'],key=lambda v:-weight(v)):
  n=norm(t['text'])[:54]
  if not n or n in labels:continue
  labels.add(n);items.append((n,t))
  if len(items)==6:break
 sector=[];relative=[];size=[];paint=[]
 for n,a in items:
  x,y=a['x'],a['y'];sector.append(('region',n,bucket(x,3),bucket(y,4)))
  size.append(('box',n,bucket(a['w'],6),bucket(a['h'],10),bucket(x-a['w']/2,4),bucket(y-a['h']/2,5)))
  paint.append(('paint',n,shade(a['color']),shade(a['bg'])))
  others=[(k,z) for k,z in items if k!=n]
  if not others:continue
  k,b=min(others,key=lambda kv:math.hypot(x-kv[1]['x'],y-kv[1]['y'])+.85*abs(a['w']-kv[1]['w'])+.85*abs(a['h']-kv[1]['h']))
  dx=b['x']-x;dy=b['y']-y
  aligned=(abs(dx)<.025,abs(dy)<.025,abs(dx+(a['w']-b['w'])/2)<.025,abs(dy+(a['h']-b['h'])/2)<.025)
  relative.append(('peer',n,k,('right' if dx>0 else 'left') if abs(dx)>abs(dy) else ('below' if dy>0 else 'above'),aligned))
 return [('page2',*v) for v in stages([sector,relative,paint,size])]

def extras(view, n):
 a=limited(web_atoms(view),n)
 left=max(0,n//4-len(a))
 slots=collections.defaultdict(list)
 for item in view['items']:
  key=' '.join(unicodedata.normalize('NFKC',str(item.get('text') or '')).casefold().split())
  if key:slots[key].append(item)
 names=sorted((key for key,v in slots.items() if len(v)==1),key=lambda x:(-len(x),x))[:8]
 choice=[('anchor',k,axis,cut,slots[k][0][axis]>=cut) for cut in (.5,.25,.75) for k in names for axis in ('x','y')]
 answer=a|set(choice[:left])
 assert 4*len(answer)<=n
 return answer
def filtered(prior,view):
 ignore=below(view)
 return {r for r in prior if not(r[:2]==('atom','text') and r[2] in ignore)}
def augment(prior,view):
 core=filtered(prior,view)
 new=extras(view,len(core))
 assert not core&new and 4*len(new)<=len(core)
 return core|new
@lru_cache(maxsize=1)
def bank():
 p=Path(os.environ['UC_WEB_BANK'])
 raw=p.read_bytes()
 if hashlib.sha256(raw).hexdigest()!=os.environ['UC_WEB_BANK_SHA']:raise RuntimeError('unverified Web bank')
 return json.loads(raw)
def apply_record(r,ref,pred):
 if r['gen_lang']!='html' or r['expected_lang']!='html' or r['gen_image'] is None:return ref,pred
 key=hashlib.sha256(r['gt_code'].encode()).hexdigest()
 tgt=bank()[key]
 if tgt is None:return ref,pred
 generated=r['gen_image'].info.get('web_view')
 if not generated:
  r['web_missing']=1.
  return ref,pred
 a,b=augment(ref[0],tgt),augment(pred[0],generated)
 r['web_applied']=1.
 r['web_anchor_count']=float(sum(v[0]=='anchor'for v in a))
 r['web_extra_share']=float(sum(v[0] in ('anchor','page2') for v in a))/max(1,len(a))
 return (a,ref[1]),(b,pred[1])
