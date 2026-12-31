"""HTML structure/text integrity helpers (model DOM and visible text must be preserved)."""
from _prelude import *
from bs4 import BeautifulSoup

def norm(s):return ''.join(c for c in unicodedata.normalize('NFKC',str(s)).lower() if c.isalnum())
class Codes(HTMLParser):
 def __init__(self,s):
  super().__init__(convert_charrefs=False);self.tokens=[];self.tags=[];self.omit=[];self.body=False;self.visible=[];self.closing=[]
  self.feed(s);self.close()
 def handle_starttag(self,t,attrs):
  if t=='body':self.body=True
  if t in ('style','script','head','title','template','noscript'):self.omit.append(t)
  self.tags.append(t); self.tokens.append(('tag',t,[(k,v)for k,v in attrs if k!='style']))
 def handle_endtag(self,t):
  self.closing.append(t)
  if t=='body':self.body=False
  if t in self.omit:self.omit.remove(t)
  self.tokens.append(('end',t))
 def handle_data(self,s):
  self.tokens.append(('data',s))
  if self.body and not self.omit and s.strip():self.visible.append(s)
 def handle_charref(self,x):self.tokens.append(('char',x))
 def handle_entityref(self,x):self.tokens.append(('entity',x))
 def handle_comment(self,x):self.tokens.append(('comment',x))
 def handle_decl(self,x):self.tokens.append(('decl',x))
 def sig(self):return H(json.dumps(self.tokens,ensure_ascii=False).encode())
def structure(src):return Codes(src).sig()
def same(a,b):return a==b or structure(a)==structure(b)
def closed(s):return bool(re.search(r'(?is)<html\b[^>]*>.*?<body\b[^>]*>.*?</body\s*>\s*</html\s*>',s))
def visible(s):
 q=Codes(s)
 return sum(len(t.strip()) for t in q.visible)
def syntax(s):
 # Only append necessary closers; remove a dangling partial tag or incomplete stylesheet only.
 if closed(s):return s
 if not re.search(r'(?is)<body\b[^>]*>',s):return s
 out=re.sub(r'(?is)<[^>]*$','',s)
 for kind in ('style','script'):
  last=out.lower().rfind('<'+kind)
  if last>out.lower().rfind('</'+kind) and last>out.lower().rfind('<body'):
   out=out[:last]
 class End(HTMLParser):
  def __init__(self):
   super().__init__();self.nodes=[]
  def handle_starttag(self,k,attrs):
   if k not in set('area base br col embed hr img input link meta param source track wbr'.split()):self.nodes.append(k)
  def handle_endtag(self,k):
   if k in self.nodes:self.nodes=self.nodes[:len(self.nodes)-1-self.nodes[::-1].index(k)]
  def handle_startendtag(self,k,attrs):pass
 q=End();q.feed(out);q.close()
 if len(q.nodes)>120:return s
 out=out.rstrip()+''.join('</'+v+'>' for v in reversed(q.nodes))+'\n'
 if not closed(out)or not visible(out):return s
 return out
class TagIndex(HTMLParser):
 def __init__(self,source):
  super().__init__(convert_charrefs=False);self.tags=collections.defaultdict(list)
  self.starts=[0]+[m.end()for m in re.finditer('\n',source)]
  self.feed(source);self.close()
 def handle_starttag(self,tag,attrs):
  row,col=self.getpos();p=self.starts[row-1]+col;tagtxt=self.get_starttag_text()
  self.tags[tag].append((p,tagtxt,[v for k,v in attrs if k=='style']))
style_re=re.compile(r"""(?is)(\s+style\s*=\s*)(?:"[^"]*"|'[^']*'|[^\s>]+)""")
def merge(src,operations):
 """One non-overlapping source edit per touched element, no new stylesheet, no new DOM or text."""
 idx=TagIndex(src);changes=[];tracked=set()
 for op in operations:
  t=op['key'];lst=idx.tags.get(t,[])
  if len(lst)!=op['count']or not 0<=op['index']<len(lst):raise ValueError('DOM mismatch')
  start,oldtag,styles=lst[op['index']]
  assert start not in tracked and src[start:start+len(oldtag)]==oldtag
  tracked.add(start)
  if len(styles)>1 or (styles and (styles[0]or'').replace('\r\n','\n')!=(op['orig']or'')):raise ValueError('style mismatch')
  assign=';'.join(k+':'+v+' !important'for k,v in op['props'].items())
  if styles:
   decl=(styles[0]or'').rstrip().rstrip(';')+';'+assign
   matches=list(style_re.finditer(oldtag))
   if len(matches)!=1:raise ValueError('ambiguous delimiter')
   k=matches[0];new=oldtag[:k.start()]+' style="'+html.escape(decl,quote=True)+'"'+oldtag[k.end():]
  else:
   if op['orig']is not None:raise ValueError('attribute mismatch')
   k=oldtag.rfind('/>') if oldtag.endswith('/>')else len(oldtag)-1
   new=oldtag[:k]+' style="'+html.escape(assign,quote=True)+'"'+oldtag[k:]
  changes.append((start,len(oldtag),new))
 for at,n,text in sorted(changes,reverse=True):src=src[:at]+text+src[at+n:]
 return src
def digest_visible(page):
 return h(page.evaluate('''()=> JSON.stringify([document.body.innerText,Array.from(document.images,x=>[x.getAttribute("src"),x.getAttribute("alt")]),document.querySelectorAll("body *").length])''').encode())


def check_dedup(v):
    """Design2Code's own dedup pass, when a checkout is available (env DESIGN2CODE_SOURCE_ROOT)."""
    root = os.environ.get("DESIGN2CODE_SOURCE_ROOT")
    if not root:
        return v
    sys.path.insert(0, root)
    import Design2Code.data_utils.dedup_post_gen as dd
    mem = {"s.html": v}

    class Sink(io.StringIO):
        def close(self):
            if not self.closed:
                mem["s.html"] = self.getvalue()
            super().close()

    def ram(path, mode, **kw):
        return io.StringIO(mem[path]) if mode == "r" else Sink()

    saved = (getattr(dd, "open", None), dd.os)
    dd.open = ram
    dd.os = types.SimpleNamespace(rename=lambda a, b: None)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            dd.check_repetitive_content("s.html")
    finally:
        dd.os = saved[1]
        if saved[0] is None:
            del dd.open
        else:
            dd.open = saved[0]
    return mem["s.html"]


def integrity(before,after):
 def measure(v):
  doc=BeautifulSoup(v,'html.parser')
  return doc.get_text(' ',strip=True),len(doc.find_all('img')),len(doc.find_all('a'))
 if measure(before)!=measure(after):return False
 a=check_dedup(before);b=check_dedup(after)
 if b==after and a==before:return True
 return measure(a)==measure(b)
