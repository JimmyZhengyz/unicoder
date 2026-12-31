"""Lexical SVG counts only. No parsing, execution or transfer of original SVG code."""
import re,collections,hashlib,json,sys
from pathlib import Path
skip=r'defs|clipPath|mask|style|script|symbol|pattern|marker|metadata|desc|title'
shapes=r'path|rect|circle|polygon|line|polyline|ellipse|use|image|text'
pat=re.compile(r'<!--.*?-->|<\s*(/?)\s*(?:\w+:)?('+skip+'|'+shapes+r')\b([^>]*)(?:>|\Z)',re.S|re.I)
def flags(code):
 s=code.strip()
 start=re.search(r'<(?:\w+:)?svg\b([^>]*)>',s,re.I|re.S)
 if start:s=s[start.end():]
 depth=0;tags=[];rects=[]
 for m in pat.finditer(s):
  close,kind,attr=m.groups()
  if kind is None:continue
  kind=kind.lower()
  if kind in skip.lower().split('|'):
   if close:depth=max(0,depth-1)
   elif not attr.rstrip().endswith('/'):depth+=1
   continue
  if depth or close:continue
  tags.append(kind)
  if kind=='rect':rects.append(re.sub(r'\s+',' ',m[0].strip()))
 return dict(first=tags[0] if tags else 'unknown',second=tags[1] if len(tags)>1 else 'none',rect10=max(collections.Counter(rects).values(),default=0)>=10,early_rect='<rect' in code.strip()[:500].lower(),early_path='<path' in code.strip()[:500].lower(),n_shapes=len(tags),path_any='path' in tags)
if __name__=='__main__':
 z=[]
 for f in sorted(Path('probe').glob('rank?.jsonl')):
  assert hashlib.sha256(f.read_bytes()).hexdigest()==json.load(f.with_suffix('.json').open())['checksum']
  for v in map(json.loads,f.read_bytes().splitlines()):
   if v['domain']=='svg':z.append(dict(id=v['id'],index=v['index'],tokens=v['tokens'],finish=v['finish'],**flags(v['response'])))
 assert len(z)==1024
 print(json.dumps(z,separators=(',',':')))
