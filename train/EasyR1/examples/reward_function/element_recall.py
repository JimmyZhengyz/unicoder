"""Two matched set-recall representations, sharing the same extracted facts."""
from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from examples.reward_function.symbolic_attributes import normalize_text


def flat_atoms(attrs):
    return {(k, str(v)) for k in ("text", "color", "structure", "geometry") for v in attrs.get(k, []) if str(v)}


def make_sets(attrs, assignments):
    """Both arms see the same marginals. Only the association slot changes.

    Collapse repeated identical facts within an owner. In the unbound arm,
    preserve the count of owners for a value but remove their identities.
    """
    common = {("atom", k, v) for k, v in flat_atoms(attrs)}
    owners = defaultdict(set)
    for category, value, owner in assignments:
        if value and owner:
            owners[(str(category), str(value))].add(str(owner))
    plain, bound = set(), set()
    for (k, v), names in owners.items():
        common.add(("visible", k, v))
        for i, owner in enumerate(sorted(names)):
            plain.add(("slot", k, v, str(i)))
            bound.add(("slot", k, v, owner))
    return common | plain, common | bound


def compare_sets(expected, predicted):
    overlap = len(expected & predicted)
    return (overlap / (len(expected) + 1e-6), overlap / max(1, len(predicted)),
            len(predicted) / max(1, len(expected)), len(expected))


def chart_roles(fig):
    """Read the visible artists after draw; ignore local variable/handle names."""
    from matplotlib.colors import to_hex
    w, h = fig.get_size_inches() * fig.dpi
    renderer = fig.canvas.get_renderer()
    facts = set()

    def add(label, role, owner):
        if label is None or not label.get_visible() or label.get_alpha() == 0:
            return
        text = normalize_text(label.get_text())
        if not text:
            return
        try:
            box = label.get_window_extent(renderer=renderer)
            if box.width <= 0 or box.height <= 0 or box.x1 < 0 or box.y1 < 0 or box.x0 > w or box.y0 > h:
                return
            if role == "note":
                owner += f"/{int(4*box.x0/w)},{int(4*box.y0/h)}"
            facts.add(("visible_text", text, owner + "/" + role))
            facts.add(("label_paint", to_hex(label.get_color()), owner + "/" + role))
        except (AttributeError, TypeError, ValueError):
            return

    for ax in fig.axes[:48]:
        if not ax.get_visible():
            continue
        b = ax.get_position()
        loc = f"panel{min(2,max(0,int(3*(b.x0+b.width/2))))},{min(2,max(0,int(3*(b.y0+b.height/2))))}"
        add(ax.title, "title", loc)
        for axis, name in ((ax.xaxis,"x"), (ax.yaxis,"y")):
            if ax.axison and axis.get_visible():
                add(axis.label, name + "label", loc)
                for z in axis.get_majorticklabels()[:32]:
                    add(z, name + "tick", loc)
        for label in ax.texts[:64]:
            add(label, "note", loc)
        legend = ax.get_legend()
        if legend is not None and legend.get_visible():
            for z in legend.get_texts()[:32]:
                add(z, "legend", loc)
        for ln in ax.lines[:48]:
            if ln.get_visible() and ln.get_alpha() != 0 and not str(ln.get_label()).startswith("_"):
                try:
                    facts.add(("line_color",to_hex(ln.get_color()),loc+"/"+normalize_text(str(ln.get_label()))))
                except (TypeError, ValueError):
                    pass
    for label in fig.texts[:32]:
        add(label, "note", "figure")
    return sorted(facts)[:384]


# Geometry and text come from a layout query performed by the renderer.
# No generated script is required to obtain these features.
DOM_QUERY = """() => {
 const out = [];
 const W=innerWidth,H=innerHeight;
 for (const x of document.body.querySelectorAll('*')) {
   if (out.length>=128) break;
   const s=getComputedStyle(x), r=x.getBoundingClientRect();
   if(r.width<2||r.height<2||r.bottom<=0||r.right<=0||r.left>=W||r.top>=H||
      s.visibility!='visible'||s.display=='none'||Number(s.opacity)<0.03) continue;
   const t=[...x.childNodes].filter(q=>q.nodeType===3).map(q=>q.textContent).join(' ').trim().slice(0,256);
   const tag=x.tagName.toLowerCase();
   if (!t && !['button','input','img','textarea','select','table','nav','header','aside','footer'].includes(tag)) continue;
   if(x.closest('[hidden],[aria-hidden=true]')) continue;
   const X=Math.max(0,Math.min(W-1,(Math.max(0,r.left)+Math.min(W,r.right))/2));
   const Y=Math.max(0,Math.min(H-1,(Math.max(0,r.top)+Math.min(H,r.bottom))/2));
   const front=document.elementFromPoint(X,Y);
   if (front && front!==x && !x.contains(front) && !front.contains(x)) continue;
   out.push([tag,t,s.color,s.backgroundColor,X/W,Y/H,Math.min(1,r.width/W),Math.min(1,r.height/H)]);
 }
 return out;
}"""


def html_roles(rows):
    facts = set()
    for tag, text, color, background, x, y, w, h in rows:
        zone = f"{min(3,int(x*4))},{min(3,int(y*4))}"
        role = "heading" if tag in ("h1","h2","h3","h4","h5","h6") else (
            "action" if tag in ("button","a","input","select") else "body")
        content = normalize_text(text)
        if content:
            owner = role + "/" + zone
            facts.add(("visible_text", content, owner))
            facts.add(("text_ink", color, owner))
            facts.add(("block_size", str((round(w*4),round(h*8))), owner))
        if background not in ("transparent","rgba(0, 0, 0, 0)"):
            facts.add(("background",background,role+"/"+zone))
        if not content:
            facts.add(("widget",tag,zone))
    return sorted(facts)


def svg_roles(im):
    """Discrete visible components and local parts, independent of SVG path syntax."""
    import cv2
    import numpy as np
    from PIL import Image

    z = np.asarray(im.convert("RGB").resize((96,96),Image.Resampling.BOX),dtype=np.uint8)
    mask = (z.min(axis=2)<236).astype(np.uint8)
    count, labels, boxes, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    facts = set()
    for j in sorted(range(1,count),key=lambda q:-int(boxes[q,4]))[:24]:
        x,y,w,h,area = map(int,boxes[j])
        if area<6:
            continue
        cx,cy = centers[j]
        loc=f"{int(cx//24)},{int(cy//24)}"
        fill = tuple((np.median(z[labels==j],axis=0)//64).astype(int).tolist())
        shape = "flat" if w>1.6*h else "tall" if h>1.6*w else "even"
        facts.add(("component_shape",shape,loc))
        facts.add(("component_color",str(fill),loc))
        facts.add(("component_size",str((round(w/16),round(h/16))),loc))
    # Preserve the distribution of local ink labels in both arms, binding
    # them to their actual cells only in the experimental arm.
    for y in range(4):
        for x in range(4):
            patch=z[24*y:24*y+24,24*x:24*x+24]
            inside=patch.min(axis=2)<236
            if inside.sum()<10:
                continue
            loc=f"{x},{y}"
            facts.add(("tile_occupancy",str(int(inside.mean()*3)),loc))
            if inside.sum()>=40:
                rgb=tuple((np.median(patch[inside],axis=0)//64).astype(int).tolist())
                facts.add(("tile_color",str(rgb),loc))
    return sorted(facts)


def visible_roles(lang, im):
    if lang=="svg":
        return svg_roles(im)
    return im.info.get("owner_roles",[])


@lru_cache(maxsize=1)
def role_bank():
    p=Path(os.environ["UNICODER_ROLE_BANK"])
    raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=os.environ["UNICODER_ROLE_BANK_SHA256"]:
        raise ValueError("Reference role-bank checksum failed")
    return json.loads(raw)


def reference_roles(code):
    return role_bank()[hashlib.sha256(code.encode()).hexdigest()]
