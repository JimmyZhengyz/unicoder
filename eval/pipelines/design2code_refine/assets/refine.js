({mode,anchors=[],fill=[],targetH=720}={})=>{
 const dims=()=>[Math.max(1280,document.documentElement.scrollWidth,document.body.scrollWidth),Math.max(720,document.documentElement.scrollHeight,document.body.scrollHeight)]
 const [W,H]=dims(), $$=s=>Array.from(document.querySelectorAll(s)), clamp=(v,l,r)=>Math.max(l,Math.min(r,v));
 const rgb=t=>t.match(/[\d.]+/g)?.map(Number)||[], hex=v=>'rgb('+v.slice(0,3).map(Math.round).join(',')+')';
 const dist=(a,b)=>Math.max(...a.slice(0,3).map((v,k)=>Math.abs(v-b[k])));
 const lum=v=>v.slice(0,3).map(x=>x/255).map(x=>x<.04045?x/12.92:Math.pow((x+.055)/1.055,2.4)).reduce((s,v,i)=>s+v*[.2126,.7152,.0722][i],0);
 const ratio=(a,b)=>(Math.max(lum(a),lum(b))+.05)/(Math.min(lum(a),lum(b))+.05);
 function sel(e){let z=[];while(e&&e!==document.body&&e!==document.documentElement){
   let j=1;for(let p=e.previousElementSibling;p;p=p.previousElementSibling)if(p.localName===e.localName)j++;
   if(!/^[a-z][a-z0-9-]*$/.test(e.localName))return '';
   z.unshift(e.localName+':nth-of-type('+j+')');e=e.parentElement
  }return e===document.body&&z.length?'body>'+z.join('>'):''}
 const walker=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT), nodes=[];
 for(let t=walker.nextNode();t;t=walker.nextNode()){
  const e=t.parentElement;if(!e||!t.textContent.trim()||e.closest('style,script,template,noscript,svg')||!e.checkVisibility({checkOpacity:true,checkVisibilityCSS:true}))continue
  const rg=new Range();rg.selectNodeContents(t);const b=rg.getBoundingClientRect()
  if(b.width<=0||b.height<=0||b.bottom<=0||b.right<=0)continue
  nodes.push({e,rg,t:t.textContent.trim()})
 }
 const box=b=>({x:(b.left+b.right)/2,y:(b.top+b.bottom)/2,w:b.width,h:b.height,l:b.left,t:b.top,b:b.bottom,r:b.right});
 const panels=()=>{
  const ret=[]
  for(let e of $$('header,nav,main,footer,section,article,aside,div,ul,td,button,li')){
   const s=getComputedStyle(e),r=e.getBoundingClientRect(),bg=rgb(s.backgroundColor);
   if(bg.length<3||bg[3]<1||s.backgroundImage!=='none'||Number(s.opacity)<1||!e.checkVisibility({checkOpacity:true,checkVisibilityCSS:true}))continue;
   if(r.width<48||r.height<22||r.width*r.height>H*W*.55||r.left<-3||r.right>W+3||r.top< -3||r.bottom>H+3)continue;
   const path=sel(e);if(!path||document.querySelector(path)!==e)continue;
   ret.push({path,box:[r.left/W,r.top/H,r.width/W,r.height/H],rgb:bg.slice(0,3)})
   if(ret.length>=150)break
  }
  return ret
 };
 const a=anchors.map(t=>({...t,e:nodes[t.index]?.e})).filter(t=>t.e);
 const shortened=(r)=>({W:r.W,H:r.H,vis:r.vis,over:r.over,clipped:r.clipped,bad:r.bad,n:nodes.length,dist:r.dist,mean:r.cost,shape:r.boxes.map(b=>[b.x,b.y,b.w,b.h].map(n=>Math.round(n*8)))})
 function measure(){
   let [W,H]=dims(),vis=[],over=[],bad=[],clipped=[];
   const boxes=nodes.map((v,i)=>{
    const b=box(v.rg.getBoundingClientRect())
    if(b.w>0&&b.h>0&&b.x>0&&b.y>0&&b.x<W&&b.y<H){
     vis.push(i)
     const z=document.elementFromPoint(b.x,b.y)
     if(z&&!v.e.contains(z)&&!z.contains(v.e))bad.push(i)
     if(b.l< -2||b.t< -2||b.r>W+2)clipped.push(i)
    }
    return b
   })
   const sweep=vis.slice().sort((i,j)=>boxes[i].t-boxes[j].t)
   for(let ii=0;ii<sweep.length;ii++){
    const i=sweep[ii],u=boxes[i];
    for(let jj=ii+1;jj<sweep.length;jj++){
     const j=sweep[jj],v=boxes[j];if(v.t>=u.b-1)break;
     const dx=Math.min(u.r,v.r)-Math.max(u.l,v.l),dy=Math.min(u.b,v.b)-Math.max(u.t,v.t)
     if(dx>2&&dy>2&&dx*dy>.06*Math.min(u.w*u.h,v.w*v.h))over.push(Math.min(i,j)+':'+Math.max(i,j))
    }
   }
   const d=a.map(z=>{const b=boxes[z.index];return Math.max(Math.abs(b.x/W-z.target.x),Math.abs(b.y/H-z.target.y))});
   return {W,H,boxes,vis,over:over.sort(),bad,clipped,dist:d,cost:d.reduce((s,x)=>s+x,0)/Math.max(1,d.length)}
 }
 const zero=measure()
 if(mode==='scan'||mode==='verify')return {v:zero.boxes.map((b,i)=>({t:nodes[i].t,x:b.x/W,y:b.y/H,w:b.w/W,h:b.h/H})),panels:mode==='scan'?panels():[],info:shortened(zero)}
 const edits=new Map(),remember=(e,k,t)=>{if(!edits.has(e))edits.set(e,new Map());edits.get(e).set(k,t)}
 const result=()=>{
  let z=''
  for(let [e,kv]of edits){let path=sel(e);if(!path||document.querySelector(path)!==e)continue
   z+=path+'{'+[...kv].map(([k,t])=>k+':'+t+'!important;').join('')+'}\n'}
  return z
 }
 if(mode==='paint'){
   const bgOf=e=>{
    for(let el=e;el;el=el.parentElement){
     let st=getComputedStyle(el),c=rgb(st.backgroundColor);
     if(st.backgroundImage!=='none'||Number(st.opacity)<.99||!c.length)return null
     if(c.length===4&&c[3]===0)continue;
     if(c.length===4&&c[3]<.99)return null
     return c.slice(0,3)
    }return [255,255,255]
   };
   let panelsDone=0,fgDone=0;
   for(const v of fill){
    const e=document.querySelector(v.path)
    if(!e||e.querySelector('img,video,svg,canvas,input,iframe'))continue
    const below=nodes.filter(z=>e.contains(z.e))
    if(below.some(z=>{const fg=rgb(getComputedStyle(z.e).color);const bg=bgOf(z.e);return !bg||!fg.length||ratio(fg,v.rgb)<Math.min(3,ratio(fg,bg))}))continue
    e.style.setProperty('background-color',hex(v.rgb),'important');remember(e,'background-color',hex(v.rgb));panelsDone++
   }
   const fg=new Map()
   for(const z of a){
    const e=z.e,c=z.target
    if(!c.fg||c.p<.74||z.confidence<.88||!sel(e)||e.querySelector('img,canvas,svg,video,input')||e.children.length>3)continue
    if(!fg.has(e))fg.set(e,[]);fg.get(e).push(c)
   }
   for(let [e,L]of fg){
    const all=nodes.filter(n=>e.contains(n.e));if(all.length>L.length)continue
    const old=rgb(getComputedStyle(e).color),bg=bgOf(e)
    if(!bg||old.length<3||old[3]<.98||L.some(c=>dist(c.fg,L[0].fg)>14))continue
    const ink=L[0].fg
    if(dist(ink,old)<4||dist(bg,L[0].bg)>62||ratio(ink,bg)<Math.max(1.75,Math.min(3.5,ratio(old,bg)*.8)))continue
    e.style.setProperty('color',hex(ink),'important');remember(e,'color',hex(ink));fgDone++;
   }
   return {css:result(),panels:panelsDone,ink:fgDone,after:shortened(measure())}
 }
 if(mode!=='layout')throw Error('unknown pass')
 const med=v=>{v=v.slice().sort((x,y)=>x-y);return (v[Math.floor(v.length/2)]+v[Math.floor((v.length-1)/2)])/2}
 const safe=(r,orig)=>r.W<=orig.W+1&&Math.abs(r.H-targetH)<=Math.abs(zero.H-targetH)+10&&Math.abs(r.H-zero.H)<=Math.max(48,zero.H*.16)&&orig.vis.every(i=>r.vis.includes(i))&&['clipped','over','bad'].every(k=>r[k].every(e=>orig[k].includes(e)))&&r.dist.every((v,j)=>v<=orig.dist[j]+.014)
 let state=zero,moves=0,trials=0
 if(a.length>=2&&nodes.length<=240){
  const parents=new Map()
  for(const z of a){
   for(let e=z.e;e&&e!==document.body;e=e.parentElement){
    if(!/^(DIV|P|MAIN|NAV|UL|H1|H2|H3|H4|H5|FOOTER|LABEL|SECTION|ASIDE|ARTICLE|A|LI|TD|TH|HEADER|BUTTON|SMALL|STRONG|SPAN|FORM)$/.test(e.tagName))continue
    if(!parents.has(e))parents.set(e,[]);parents.get(e).push(z)
   }
  }
  function apply(e,cmds){
   const path=sel(e);if(!path||document.querySelector(path)!==e)return
   let best=state,op=null
   for(const [key,val] of cmds){
    if(trials>=122)break
    const prior=e.getAttribute('style')
    e.style.setProperty(key,val,'important')
    const r=measure();trials++
    if((best.cost-r.cost)*a.length>.0018&&safe(r,zero)&&safe(r,state)){
     let clip=false
     for(let p=e.parentElement;p&&p!==document.body;p=p.parentElement){
      let st=getComputedStyle(p)
      if(['hidden','clip','auto','scroll'].includes(st.overflowX)||['hidden','clip','auto','scroll'].includes(st.overflowY)){
       const b=p.getBoundingClientRect()
       for(const z of parents.get(e)){const u=r.boxes[z.index];if(u.l<b.left-3||u.r>b.right+3||u.t<b.top-3||u.b>b.bottom+3)clip=true}
      }
     }
     if(!clip){best=r;op=[key,val]}
    }
    if(prior===null)e.removeAttribute('style');else e.setAttribute('style',prior)
   }
   if(op){e.style.setProperty(...op,'important');remember(e,...op);state=best;moves++}
  }
  let cmp=[...parents.entries()].filter(([e,g])=>g.length>=2)
  const area=e=>{const r=e.getBoundingClientRect();return r.width*r.height}
  cmp.sort(([e,g],[f,h])=>h.length-g.length||area(e)-area(f))
  const seen=new Set()
  for(let [e,g] of cmp){
   if(trials>=46||moves>=8)break
   const k=g.map(z=>z.index).join(',');if(seen.has(k))continue
   const b=e.getBoundingClientRect(),s=getComputedStyle(e)
   if(s.display==='contents'||s.display==='inline'||['sticky','fixed'].includes(s.position)||b.width<20||b.height<12||b.width*b.height>W*H*.86)continue
   const dx=g.map(z=>z.target.x*state.W-state.boxes[z.index].x),dy=g.map(z=>z.target.y*state.H-state.boxes[z.index].y)
   const move=x=>{const d=med(x),n=x.filter(v=>Math.sign(v)===Math.sign(d)&&Math.abs(v-d)<=Math.max(35,Math.abs(d)*.60)).length;return n>=.66*x.length&&Math.abs(d)>4?d:0}
   const tx=clamp(move(dx),-220,220),ty=clamp(move(dy),-Math.min(H*.18,250),Math.min(H*.18,250)),ideas=[]
   const tr=translate(e)
   if(tr&&(tx||ty)){for(let f of [1,.55])ideas.push(['translate',Math.round(tr.x+f*tx)+'px '+Math.round(tr.y+f*ty)+'px'])}
   const range=t=>Math.max(...t)-Math.min(...t)
   for(const axis of ['x','y']){
    const v=g.map(z=>state.boxes[z.index][axis]),t=g.map(z=>z.target[axis]*(axis==='x'?state.W:state.H))
    if(range(v)<65)continue
    const scale=range(t)/range(v)
    if(scale<.6||scale>1.5||Math.abs(scale-1)<.06)continue
    if(axis==='x'&&b.width>110)ideas.push(['width',Math.round(clamp(b.width*scale,b.width*.76,Math.min(W,b.width*1.22)))+'px'])
    if(/flex|grid/.test(s.display)){
     const n=axis==='x'?'column-gap':'row-gap',gap=parseFloat(s.getPropertyValue(n))||0;
     ideas.push([n,Math.round(clamp(gap+(range(t)-range(v))/(g.length-1),0,80))+'px'])
    }
   }
   if(ideas.length){seen.add(k);apply(e,ideas)}
  }
  function translate(e){
    const q=getComputedStyle(e).translate
    if(!q||q==='none')return {x:0,y:0}
    if(!/^-?[\d.]+px( -?[\d.]+px)?$/.test(q))return null
    const t=q.split(' ').map(parseFloat);return {x:t[0],y:t[1]||0}
  }
  const ordered=a.map((t,i)=>[t,i]).sort((a,b)=>state.dist[b[1]]-state.dist[a[1]])
  for(const [z,j]of ordered){
   if(trials>=122||moves>=27)break
   if(state.dist[j]<.005)continue
   let e=z.e;while(e&&e!==document.body&&(!parents.has(e)||getComputedStyle(e).display==='inline')&&e.parentElement&&parents.get(e.parentElement)?.length===1)e=e.parentElement
   if(!e||!parents.has(e)||parents.get(e).length!==1||e===document.body)continue
   if(nodes.filter(n=>e.contains(n.e)).length>1||e.querySelector('img,video,svg,iframe,canvas'))continue
   const s=getComputedStyle(e);if(['sticky','fixed'].includes(s.position))continue
   let b=state.boxes[z.index],dx=z.target.x*state.W-b.x,dy=z.target.y*state.H-b.y;
   const sx=clamp(dx,-150,150),sy=clamp(dy,-Math.min(H*.1,150),Math.min(H*.1,150)),tr=translate(e),ideas=[]
   if(s.display!=='inline'&&s.display!=='contents'){
    if(tr)for(const f of [1,.65,.3])ideas.push(['translate',Math.round(tr.x+sx*f)+'px '+Math.round(tr.y+sy*f)+'px'])
    if(Math.abs(dx)>10)for(const side of ['center',dx>0?'right':'left'])ideas.push(['text-align',side])
   }else if(Math.abs(dx)>6){
    const x=parseFloat(s.marginLeft)||0;ideas.push(['margin-left',Math.round(clamp(x+sx,-8,100))+'px'])
   }
   apply(e,ideas)
  }
 }
 return {css:result(),after:shortened(state),tries:trials,accepted:moves,before:shortened(zero)}
}
