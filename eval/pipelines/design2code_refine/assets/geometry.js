/* Input: native screenshot OCR and current prediction DOM only. Outputs CSS. No target HTML. */
({ocr,verify=false,inW,inH})=>{
 if(!Number.isFinite(inW)||!Number.isFinite(inH)||inW<128||inH<128)throw Error("image dimensions");
 // Derive document geometry from input image only, never from a reference page.
 const srcRatio=inH/inW, preferred=Math.max(720,1280*srcRatio);
 const docSize=()=>[Math.max(1280,document.documentElement.scrollWidth,document.body.scrollWidth),Math.max(720,document.documentElement.scrollHeight,document.body.scrollHeight)];
 const W=1280,H=720;
 if(!document.body || !document.head || innerWidth!==W || innerHeight!==H)throw Error('viewport');
 const norm=t=>t.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]/gu,'');
 const uniq=xs=>{let m=new Map();for(const x of xs){let k=norm(x.t);if(k.length>=3 && !/^\d+$/.test(k))m.set(k,m.has(k)?null:x)}return new Map([...m].filter(([k,v])=>v))};
 const targets=uniq(ocr),sel=e=>{let s=[];while(e&&e!==document.body&&e!==document.documentElement){
  let j=1;for(let r=e.previousElementSibling;r;r=r.previousElementSibling)if(e.localName===r.localName)j++;
  if(!/^[a-z][a-z0-9-]*$/.test(e.localName))return '';
  s.unshift(e.localName+':nth-of-type('+j+')');e=e.parentElement;
 }return e===document.body && s.length?'body>'+s.join('>'):''};
 const texts=[],walker=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
 for(let t=walker.nextNode();t;t=walker.nextNode()){
  let e=t.parentElement;if(!e||!t.textContent.trim()||e.closest('script,style,template,svg,noscript')||!e.checkVisibility({checkOpacity:true,checkVisibilityCSS:true}))continue;
  let range=new Range();range.selectNodeContents(t);let b=range.getBoundingClientRect();if(!b.width||!b.height||b.right<=0||b.bottom<=0)continue;
  texts.push({e,t:t.textContent.trim(),range,id:texts.length})
 }
 if(texts.length>300)return {css:'',reason:'large',matches:0,history:[],protected:true};
 const pred=uniq(texts),anchors=[];
 for(let [k,t]of pred){let v=targets.get(k);if(v && v.p>=.7 && v.x>=0 && v.x<=1 && v.y>=0 && v.y<=1)
   anchors.push({e:t.e,i:t.id,tx:v.x*W,ty:v.y*preferred})}
 const med=a=>{let v=[...a].sort((u,w)=>u-w);return (v[Math.floor(a.length/2)]+v[Math.floor((a.length-1)/2)])/2};
 const clamp=(v,l,r)=>Math.max(l,Math.min(v,r)), sum=xs=>xs.reduce((a,b)=>a+b,0);
 const ys=anchors.map(r=>r.ty/preferred);
 const inferHeight=anchors.length>=3 && Math.max(...ys)-Math.min(...ys)>=.35 && Math.min(...ys)<=.35 && Math.max(...ys)>=.65;
 function measure(){
  const [docW,docH]=docSize();
  let vis=[],bad=[],clip=[],pair=[],boxes=texts.map(z=>{
   const b=z.range.getBoundingClientRect(),x=(b.left+b.right)/2,y=(b.top+b.bottom)/2;
   let shown=b.width>0&&b.height>0&&x>=0&&x<docW&&y>=0&&y<docH;
   if(shown){
    vis.push(z.id);let u=document.elementFromPoint(x,y);
    if(u&&!(u.contains(z.e)||z.e.contains(u)))bad.push(z.id);
    if(b.left< -2||b.right>W+2||b.top< -2)clip.push(z.id);
    for(let e=z.e.parentElement;e&&e!==document.body;e=e.parentElement){
     let s=getComputedStyle(e);
     if(s.overflowX==='hidden'||s.overflowY==='hidden'||s.overflowX==='clip'||s.overflowY==='clip'){
      let r=e.getBoundingClientRect();if(x<r.left||x>r.right||y<r.top||y>r.bottom){clip.push(z.id);break}
     }
    }
   }
   return {x,y,l:b.left,r:b.right,t:b.top,b:b.bottom,w:b.width,h:b.height}
  });
  for(let ix=0;ix<vis.length;ix++)for(let j=0;j<ix;j++){
   const i=vis[ix],k=vis[j],a=boxes[i],b=boxes[k];
   const dx=Math.min(a.r,b.r)-Math.max(a.l,b.l),dy=Math.min(a.b,b.b)-Math.max(a.t,b.t);
   if(dx>2&&dy>2&&dx*dy>.08*Math.min(a.w*a.h,b.w*b.h))pair.push(i+'-'+k)
  }
  let dist=anchors.map(r=>Math.max(Math.abs(boxes[r.i].x/docW-r.tx/W),Math.abs(boxes[r.i].y/docH-r.ty/preferred)));
  let cost=sum(dist.map(r=>Math.min(.6,r)))+
   .28*sum(anchors.map(v=>Math.min(.6,Math.abs(boxes[v.i].x-v.tx)/W)));
  if(inferHeight)cost+=.075*Math.min(1,Math.abs(Math.log(docH/preferred)));
  return {boxes,vis,bad,clip,pair,cost,dist,sw:docW,sh:docH}
 }
 const before=measure(),small=s=>({coords:s.boxes.map(z=>[z.x,z.y,z.w,z.h].map(v=>Math.round(v*16))),count:texts.length,vis:s.vis,bad:s.bad,clip:s.clip,overlap:s.pair,sw:s.sw,sh:s.sh,cost:s.cost});
 if(verify||anchors.length<2)return {css:'',reason:verify?'verify':'few',matches:anchors.length,history:[],before:small(before),after:small(before),protected:true};
 const subset=(a,b)=>a.every(k=>b.includes(k));
 const tolerance=inferHeight?Math.max(16,Math.min(400,Math.floor(before.sh*.23))):0;
 const approach=state=>Math.abs(state.sh-preferred)<=Math.abs(before.sh-preferred)+6;
 const project=(a,axis)=>axis==='x'?a.tx:a.ty/preferred*(inferHeight ? .55*now.sh+.45*clamp(preferred,now.sh*.75,now.sh*1.25):now.sh);
 const safe=(m,o)=>approach(m)&&Math.abs(m.sh-before.sh)<=tolerance && m.sw<=Math.max(W,o.sw)+1 && m.sh<=o.sh*1.30+4 && m.sh>=Math.max(H,o.sh*.65)
 && subset(o.vis,m.vis)&&subset(m.pair,o.pair)&&subset(m.bad,o.bad)&&subset(m.clip,o.clip)
 && m.boxes.every((b,i)=>!o.vis.includes(i)||(b.h>0&&b.w>0&&b.h<=Math.max(3*o.boxes[i].h,o.boxes[i].h+35)))
 && m.dist.every((r,j)=>r<=o.dist[j]+.036);
 let style=document.createElement('style');document.head.appendChild(style);
 let history=[],css='',now=before,trials=0;
 function tryGroup(e,ideas,phase,support){
  let selector=sel(e);if(!selector||!ideas.length||document.querySelector(selector)!==e)return false;
  let best=now.cost,win=null;
  for(const [key,value]of ideas){
   if(trials>=162)break;
   let block=selector+'{'+key+':'+value+' !important;}';
   style.textContent=css+block;
   let trial=measure();trials++;
   if(safe(trial,now)&&safe(trial,before)&&trial.cost+.002<best){
    best=trial.cost;win={block,metric:trial,key,value}
   }
  }
  let improvement=now.cost-best;
  if(win && improvement>= (phase==='container'? .009:.005)){
   css+=win.block+'\n';history.push({phase,key:win.key,value:win.value,support,improvement});now=win.metric
  }else win=null;
  style.textContent=css;
  return !!win
 }
 if(inferHeight && Math.abs(preferred-before.sh)>24 && history.length<1){
   const bodyChild=[...document.body.children].filter(e=>e.getBoundingClientRect().height>=.5*before.sh && e.tagName!=='SCRIPT');
   if(bodyChild.length===1 && anchors.every(a=>bodyChild[0].contains(a.e)) && preferred>before.sh){
    let el=bodyChild[0],b=el.getBoundingClientRect();
    tryGroup(el,[['min-height',Math.round(b.height+Math.min(tolerance,preferred-before.sh))+'px']],'aspect',anchors.length)
   }
 }
 let containers=new Map();
 for(let a of anchors){
  for(let e=a.e;e&&e!==document.body;e=e.parentElement){
   if(!/^(HEADER|MAIN|NAV|FOOTER|ASIDE|SECTION|ARTICLE|FORM|UL|OL|DIV|TABLE|LI|FIELDSET|BUTTON|TR|TD)$/.test(e.tagName))continue;
   let b=e.getBoundingClientRect();
   if(b.width<40||b.height<14||!b.width||b.bottom<=0||b.left>W||b.top>now.sh)continue;
   if(!containers.has(e))containers.set(e,[]);
   containers.get(e).push(a)
  }
 }
 let priority=e=>/^(HEADER|MAIN|NAV|FOOTER|ASIDE|ARTICLE|SECTION)$/.test(e.tagName)||/header|menu|nav|footer|card|side|toolbar|main|content/i.test(e.className+' '+e.id)?1:0;
 // A parent with only one anchored child cannot become the preferred scope.
 function subparts(e,g){
  let by=new Map();
  for(const a of g){
   let q=a.e;
   if(q!==e){while(q.parentElement&&q.parentElement!==e)q=q.parentElement}
   let key=q===e?'leaf'+a.i:q;
   if(!by.has(key))by.set(key,[]);by.get(key).push(a)
  }return [...by.values()]
 }
 function agrees(parts,axis){
  let hor=axis==='x',dim=hor?W:H;
  let v=parts.map(s=>med(s.map(q=>project(q,axis)-now.boxes[q.i][axis])));
  let m=med(v);if(Math.abs(m)<5)return false;
  let aligned=v.filter(t=>m*t>0&&Math.abs(t-m)<=Math.max(.026*dim,.55*Math.abs(m))).length;
  return aligned>=Math.max(2,Math.ceil(.67*v.length))
 }
 function area(e){let r=e.getBoundingClientRect();return r.width*r.height}
 let groups=[...containers].filter(([e,r])=>r.length>=2&&subparts(e,r).length>=2)
   .sort(([u,m],[v,n])=>m.length-n.length || area(u)-area(v)||priority(v)-priority(u)||sel(v).length-sel(u).length);
 let signatures=new Set();
 for(let [e,g]of groups){
  if(trials>=108||history.length>=8)break;
  let sig=g.map(a=>a.i).join(',');if(signatures.has(sig))continue;
  let b=e.getBoundingClientRect(),s=getComputedStyle(e);
  if(s.position==='fixed'||s.position==='sticky'||s.display==='inline'||s.display==='contents')continue;
  let parts=subparts(e,g),nested=parts.some(x=>x.length>=2);
  let ideas=[],offsets=[];
  // Re-measure after every accepted child correction. A common outer container is considered only when residuals agree.
  for(let axis of ['x','y']){
   if(nested&&!agrees(parts,axis))continue;
   let u=axis==='x',v=g.map(a=>now.boxes[a.i][axis]),t=g.map(a=>project(a,axis)),delta=t.map((q,i)=>q-v[i]);
   let raw=med(delta),absolute=Math.abs(raw),cut=u?W:H;
   let mad=med(delta.map(z=>Math.abs(z-raw))),agree=delta.filter(z=>Math.abs(z-raw)<=Math.max(.035*cut,absolute*.50)).length;
   let move=clamp(Math.round(raw),u?-256:-Math.min(320,Math.round(.19*now.sh)),u?256:Math.min(320,Math.round(.19*now.sh)));
   if(absolute>=5 && mad<=Math.max(.03*cut,.50*absolute)&&agree>=Math.ceil(.67*g.length)){
    offsets.push([axis,move]);
    let side=u?'Left':'Top',prop=u?'left':'top',margin=parseFloat(s['margin'+side]),padding=parseFloat(s['padding'+side]);
    if(Number.isFinite(margin)&&margin+move>=-12)ideas.push(['margin-'+prop,Math.round(margin+move)+'px']);
    if(Number.isFinite(padding)&&padding+move>=0&&padding+move<.4*cut)ideas.push(['padding-'+prop,Math.round(padding+move)+'px']);
    if(u&&/flex|grid/.test(s.display))ideas.push(['justify-content',move>0?'flex-end':'flex-start'],['justify-content','center']);
    if(u)ideas.push(['text-align',move>0?'right':'left'],['text-align','center'])
   }
   const span=a=>Math.max(...a)-Math.min(...a);
   let r=span(t)/Math.max(1,span(v));
   if(!u && inferHeight && g.length>=3 && span(v)>50 && r>.65 && r<1.35 && Math.abs(1-r)>.06){
     let next=clamp(b.height*r,b.height-72,b.height+72);
     if(next>b.height)ideas.push(['min-height',Math.round(next)+'px']);
     let pad=parseFloat(s.paddingBottom)||0;
     let adj=clamp(Math.round(pad+next-b.height),0,96);
     if(Math.abs(adj-pad)>3)ideas.push(['padding-bottom',adj+'px'])
   }
   if(g.length>=3&&span(v)>cut*.12&&r>.45&&r<1.8&&Math.abs(1-r)>.07){
    if(u&&b.width>120)ideas.push(['width',Math.round(clamp(b.width*r,b.width*.68,Math.min(W,b.width*1.28)))+'px']);
    if(/flex|grid/.test(s.display)){
     let gap=parseFloat(u?s.columnGap:s.rowGap)||0;
     ideas.push([u?'column-gap':'row-gap',Math.round(clamp(gap+(span(t)-span(v))/(g.length-1),0,96))+'px'])
    }
   }
  }
  
  if(g.length>=3 && /flex|grid/.test(s.display) && b.width>=.25*W){
   const centers=g.map(a=>a.tx), span=Math.max(...centers)-Math.min(...centers);
   if(span>W*.24){
    if(s.display.includes('flex')&&s.flexDirection.startsWith('row'))ideas.push(['justify-content','space-between'],['justify-content','space-evenly']);
    if(s.display.includes('grid')&&s.gridTemplateColumns.split(' ').length>1)ideas.push(['justify-items','start'],['justify-items','center']);
   }
  }
  if(!ideas.length&&!offsets.length)continue;
  signatures.add(sig);
  if(offsets.length&&s.translate==='none'){
   const [x,y]=['x','y'].map(q=>(offsets.find(v=>v[0]===q)||[0,0])[1]);
   for(const k of [1,.65,.35])ideas.push(['translate',Math.round(k*x)+'px '+Math.round(k*y)+'px'])
  }
  const horiz=['margin-left','width','text-align','column-gap','padding-left','justify-content'];
  ideas.sort((a,b)=>Number(horiz.includes(b[0]))-Number(horiz.includes(a[0])));
  if(tryGroup(e,ideas,'container',g.length)){
   history.at(-1).nested=nested;history.at(-1).parts=parts.length;
  }
 }
 let mid=small(now),visited=new Set();
 for(let a of [...anchors].sort((a,b)=>now.dist[anchors.indexOf(b)]-now.dist[anchors.indexOf(a)])){
  if(history.filter(h=>h.phase==='local').length>=10||trials>=162)break;
  let e=a.e.closest('button,a,label,h1,h2,h3,h4,h5,h6,p,li,th,td,span,strong,small')||a.e;
  if(!e||visited.has(e)||anchors.filter(v=>e.contains(v.e)).length!==1)continue;
  visited.add(e);
  let dx=a.tx-now.boxes[a.i].x,dy=project(a,"y")-now.boxes[a.i].y,s=getComputedStyle(e),ideas=[];
  if(Math.abs(dx)>5){
   if(s.display!=='inline')ideas.push(['text-align',dx>0?'right':'left'],['text-align','center']);
   let offset=clamp(dx,-32,32);
   for(let k of ['margin','padding']){
    let n=(parseFloat(s[k+'Left'])||0)+offset;
    if(n>=0&&n<=96)ideas.push([k+'-left',Math.round(n)+'px'])
   }
  }
  if(Math.abs(dy)>5 && s.display!=='inline'){
   let n=(parseFloat(s.marginTop)||0)+clamp(dy,-26,26);
   if(n>=-4&&n<=80)ideas.push(['margin-top',Math.round(n)+'px'])
  }
  
  // Only move a self-contained leaf. No absolute positioning, no ungrouped runs of inline text.
  const eb=e.getBoundingClientRect(), other=e.parentElement && getComputedStyle(e.parentElement);
  if(s.display!=='inline'&&s.display!=='contents'&&s.translate==='none'&&s.position!=='fixed'&&s.position!=='sticky'
   && eb.width<W*.91 && eb.height<Math.min(now.sh*.34,240) && eb.height>0 &&
   !e.querySelector('img,svg,canvas,video,iframe') && (e.matches('button,h1,h2,h3,h4,h5,h6,p,li,th,td,label')||/grid|flex/.test(other?.display||''))){
   const mx=clamp(Math.round(dx),-168,168),my=clamp(Math.round(dy),-104,104);
   if(Math.max(Math.abs(mx),Math.abs(my))>5)for(const w of [.85,.50])ideas.push(['translate',Math.round(mx*w)+'px '+Math.round(my*w)+'px']);
  }
  tryGroup(e,ideas,'local',1)
 }
 let end=measure(),good=safe(end,before)&&now.cost+.002>=end.cost&&end.cost+.005<=before.cost;
 style.remove();return {css:good?css:'',reason:good?'ok':'no_safe_gain',matches:anchors.length,trials,sourceShape:[inW,inH],heightSupported:inferHeight,history:good?history:[],before:small(before),mid,after:small(good?end:before),protected:good||!css}
}
