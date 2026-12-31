rules=>{
 const sheet=new CSSStyleSheet();sheet.replaceSync(rules)
 const transactions=new Map();
 const supported=new Set(['text-align','margin-left','margin-top','min-height','padding-left','padding-top','padding-bottom','column-gap','row-gap','justify-content','justify-items','translate','width','color','background-color'])
 for(const rule of sheet.cssRules){
   if(!rule.selectorText)throw Error('unknown patch')
   const targets=document.querySelectorAll(rule.selectorText)
   if(targets.length!==1)throw Error('ambiguous patch')
   let e=targets[0],key=e.localName
   if(!/^[a-z][a-z0-9-]*$/.test(key))throw Error('bad tag')
   if(!transactions.has(e)){
    const tags=[...document.getElementsByTagName(key)]
    transactions.set(e,{key,index:tags.indexOf(e),count:tags.length,orig:e.getAttribute('style'),props:{}})
   }
   for(const prop of rule.style){
    let val=rule.style.getPropertyValue(prop)
    if(!supported.has(prop)||/[<>'"@;{}\\]/.test(val)||/url\(|var\(/.test(val))throw Error('invalid CSS declaration')
    transactions.get(e).props[prop]=val
   }
 }
 return [...transactions.values()]
}
