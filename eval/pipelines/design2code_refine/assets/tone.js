(ocr)=>{
 const norm=t=>t.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]/gu,'')
 const uniq=xs=>{const a=new Map();for(const z of xs){const k=norm(z.t);if(k.length>=3&&!/^\d+$/.test(k))a.set(k,a.has(k)?null:z)}return new Map([...a].filter(e=>e[1]))};
 const tg=uniq(ocr),tu=[],walk=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT)
 const choose=e=>{let z=[];while(e&&e!==document.body&&e!==document.documentElement){
  let j=1;for(let i=e.previousElementSibling;i;i=i.previousElementSibling)if(i.localName===e.localName)j++;
  if(!/^[a-z][a-z0-9-]*$/.test(e.localName))return '';
  z.unshift(e.localName+':nth-of-type('+j+')');e=e.parentElement
 }return e===document.body&&z.length?'body>'+z.join('>'):''}
 for(let t=walk.nextNode();t;t=walk.nextNode()){
  const e=t.parentElement;if(!e||!t.textContent.trim()||e.closest('script,style,template,svg,noscript')||!e.checkVisibility({checkOpacity:true,checkVisibilityCSS:true}))continue;
  const r=new Range();r.selectNodeContents(t);const b=r.getBoundingClientRect();if(!b.width||!b.height||b.right<=0||b.bottom<=0)continue;
  tu.push({e,t:t.textContent.trim()});
 }
 const rgb=s=>s.match(/[\d.]+/g)?.map(Number);
 const lum=c=>c.slice(0,3).map(x=>x/255).map(x=>x<.04045?x/12.92:((x+.055)/1.055)**2.4).reduce((s,v,i)=>s+v*[.2126,.7152,.0722][i],0);
 const contrast=(a,b)=>(Math.max(lum(a),lum(b))+.05)/(Math.min(lum(a),lum(b))+.05);
 const dist=(a,b)=>Math.max(...a.slice(0,3).map((v,j)=>Math.abs(v-b[j])));
 const results=[],sources=new Map(),unique=uniq(tu)
 for(let [k,x]of unique){
  const y=tg.get(k);if(!y||!y.fg)continue;
  let el=x.e,sel=choose(el)
  if(!sel||document.querySelector(sel)!==el||el.childElementCount||norm(el.textContent)!==k)continue
  let bg=[255,255,255],safe=true,owner=null
  for(let cur=el;cur;cur=cur.parentElement){
   let st=getComputedStyle(cur),c=rgb(st.backgroundColor);
   if(st.backgroundImage!=='none'||Number(st.opacity)<.99||!c){safe=false;break}
   if(c.length===4&&c[3]===0)continue;
   if(c.length===4&&c[3]<1){safe=false;break}
   bg=c.slice(0,3);owner=cur;break
  }
  const old=rgb(getComputedStyle(el).color)
  if(!old||!safe||old.length>3&&old[3]<.98)continue
  const rec={el,y,bg,old,owner,sel};results.push(rec)
  if(owner&&owner!==document.body&&owner!==document.documentElement){
   if(!sources.has(owner))sources.set(owner,[])
   sources.get(owner).push(rec)
  }
 }
 function valid(fg,bg,oldBG,old){
  const min=contrast(old,oldBG)>=4.5?4.5:3.0
  return contrast(fg,bg)>=min
 }
 let text='',count=0,panels=0
 // Change a solid panel only when all visible texts have independent agreeing color evidence.
 for(const [el,nodes] of sources){
  const sel=choose(el)
  if(!sel||document.querySelector(sel)!==el||nodes.length<2||tu.filter(q=>el.contains(q.e)).length!==nodes.length)continue
  if(el.querySelector('img,video,svg,canvas,input,iframe'))continue
  const rect=el.getBoundingClientRect()
  if(rect.width*rect.height>1280*document.documentElement.scrollHeight*.30)continue
  const bg=[0,1,2].map(c=>Math.round(nodes.reduce((s,q)=>s+q.y.bg[c],0)/nodes.length))
  if(dist(nodes[0].bg,bg)<8||dist(nodes[0].bg,bg)>60||nodes.some(q=>dist(q.y.bg,bg)>8||!valid(q.y.fg,bg,q.bg,q.old)))continue
  text+=sel+'{background-color:rgb('+bg.join(',')+')!important;}\n';panels++
  for(const q of nodes)q.targetBG=bg
 }
 for(const {el,y,sel,old,bg,targetBG} of results){
  const back=targetBG||bg
  if(dist(back,y.bg)>26||(!targetBG&&dist(y.fg,old)<8)||!valid(y.fg,back,bg,old))continue
  text+=sel+'{color:rgb('+y.fg.join(',')+')!important;}\n';count++
 }
 return {text,count,panels,matches:results.length}
}
