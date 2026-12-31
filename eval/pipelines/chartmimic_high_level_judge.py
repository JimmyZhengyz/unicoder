#!/usr/bin/env python3
"""ChartMimic High-L judge (official six-dimension 100-point prompt) via an OpenAI-compatible endpoint.

Settings as run: model gpt-4o (no dated snapshot), temperature 0, top_p 1, n 1, max_tokens 768,
image detail high, reference image first then generated image, <=3 attempts per pair, first valid reply kept.
Replies whose sub-scores do not sum to the stated total are invalid (retry). Parsing uses the strict parser embedded below.

Reports a conservative lower bound (missing pairs = 0; execution failures = 0) and an upper bound (missing = 100).
Env: OPENAI_API_KEY, OPENAI_BASE_URL (default https://api.openai.com/v1).
Pairs file: JSONL with {"id", "exec_ok", "reference": png path, "candidate": png path}.
"""
import argparse, base64, json, os, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ROOT / "ChartMimic/chart2code/prompts/GPT4EvaluationAgent/gpt-4-vision-preview.json"


# --- strict six-dimension reply parser ---
import re, unicodedata
from decimal import Decimal
RUBRIC=[('Chart Types',20),('Layout',10),('Text Content',20),('Data',20),('Style',20),('Clarity',10)]
class Invalid(ValueError):
 def __init__(self,reason,conflict=False):self.reason=reason;self.conflict=conflict;super().__init__(reason)
def need(ok,kind,conflict=False):
 if not ok:raise Invalid(kind,conflict)
N=r'[+\-]?(?:\d+(?:\.\d+)?|\.\d+)'
fraction=re.compile(r'(?<![\w.+\-])('+N+r')\s*(?:/|out\s+of|of)\s*('+N+r')(?!\d|\.\d)',re.I)
def parse(text):
 need(isinstance(text,str)and 1<len(text)<24000,'response_missing')
 txt=unicodedata.normalize('NFKC',text).replace('−','-').replace('⁄','/').replace('\r','\n')
 def norm(line):
  line=line.strip().replace('**','').replace('__','').replace(chr(96),'').replace('*','').replace('~','')
  line=re.sub(r'^\s*(?:#+\s*|>\s*|[-+•]\s+|\d+[.)]\s+(?=[A-Za-z]))+','',line)
  return re.sub(r'\s+',' ',line.strip()).strip('|').strip()
 lines=[t for t in map(norm,txt.splitlines())if t and not re.fullmatch('[-=_ ]{3,}',t)]
 keys={k.casefold():k for k,_ in RUBRIC}
 label=re.compile(r'^('+r'|'.join(re.escape(k) for k in keys)+r')(?=$|\s*(?:[:(\[|–—-]|\d))',re.I)
 found=[]
 for j,l in enumerate(lines):
  m=label.match(l)
  if m:found.append((j,keys[m[1].casefold()],l[m.end():].strip()))
 need([m[1]for m in found]==[k for k,v in RUBRIC],'missing_duplicate_or_reordered_dimension')
 total_re=re.compile(r'^(?:(?:final|overall|total)\s+(?:overall\s+)?)?(?:score|total)(?:\s*\(\s*(?:out of\s*)?100(?:\s*points?)?\s*\))?\s*(?::|=|[-–—]\s)?\s*(.*)$',re.I)
 total_candidates=[]
 for j in range(found[-1][0]+1,len(lines)):
  m=total_re.match(lines[j])
  if not m:continue
  # Final score may be followed by an unscored explanation. Never take the last or highest of competing scores.
  tail=m[1].strip().strip('|').strip()
  if not tail and j+1<len(lines):tail=lines[j+1]
  if not tail:continue
  u=re.fullmatch(r'\(?\s*('+N+r')\s*(?:points?)?\s*(?:(?:/|out of|of)\s*('+N+r')\s*(?:points?)?|%)?\s*\)?\s*[.!]?',tail,re.I)
  if u:
   explicit=Decimal(u[2])if u[2]else Decimal(100)
   if explicit==10 and re.match(r'(?i)^score\b',lines[j]) and any(total_re.match(q)for q in lines[j+1:]):continue
   total_candidates.append((j,Decimal(u[1]),explicit))
 need(bool(total_candidates),'total_missing_or_ambiguous')
 need(len(set((v,z)for _,v,z in total_candidates))==1,'competing_totals',True)
 end,total,cap=total_candidates[0]
 need(cap==100 and 0<=total<=100,'total_out_of_bounds',True)
 for line in lines[end+1:]:
  for check in fraction.finditer(line):
   if Decimal(check[2])==100:need(Decimal(check[1])==total,'competing_totals',True)
 scores={}
 for idx,(name,upper)in enumerate(RUBRIC):
  j,k,head=found[idx];stop=found[idx+1][0]if idx+1<len(found)else end
  need(name==k and j<stop,'section_order')
  section=' '.join([head,*lines[j+1:stop]]).strip()
  pre=re.match(r'^\(\s*(\d+)\s*(?:pts?\.?|points?)\s*\)\s*:',section,re.I)
  if pre:
   need(int(pre[1])==upper,'wrong_heading_cap',True)
   section=section[pre.end():].strip()
  fs=list(fraction.finditer(section))
  if fs:
   # Repetition is allowed only if the exact numerical pair is identical. Multiple competing values are rejected.
   vals=set((Decimal(v[1]),Decimal(v[2]))for v in fs)
   need(len(vals)==1,'ambiguous_subscore')
   val,den=next(iter(vals))
   need(den==upper,'wrong_denominator',True)
   extra=fraction.sub(' ',section)
   need(not re.search(r'(?i)\b(?:sub)?score\s*[:=]\s*'+N,extra),'ambiguous_subscore')
  else:
   markers=list(re.finditer(r'(?i)(?:\b(?:sub)?score\s*[:=]\s*|\()('+N+r')\s*(?:pt[s]?\.?|points?)?\s*\)?\s*[.!]?\s*$',section))
   if not markers:
    markers=list(re.finditer(r'(?i)(?:^[:= ]*|\s+[-–—]\s*)('+N+r')\s*(?:points?)?\s*(?:[.:|,–—-]\s+|$)',section))
   need(len(markers)==1,'subscore_missing')
   val=Decimal(markers[0][1])
  need(0<=val<=upper,'subscore_out_of_range',True)
  scores[name]=val
 need(sum(scores.values())==total,'total_mismatch',True)
 return {k:float(v)for k,v in scores.items()},float(total)

# --- end parser ---


def parse_reply(text):
    return parse(text)  # raises Invalid on malformed or sum-conflicting replies


def call(base, key, model, prompt, ref, cand):
    def img(p):
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(Path(p).read_bytes()).decode(), "detail": "high"}}
    body = {"model": model, "n": 1, "temperature": 0, "top_p": 1, "max_tokens": 768,
            "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, img(ref), img(cand)]}]}
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def self_test():
    ok = """**Chart Types (20 points):** 18/20 good
**Layout (10 points):** 9/10
**Text Content (20 points):** 15/20
**Data (20 points):** 14/20
**Style (20 points):** 17/20
**Clarity (10 points):** 8/10
**Total Score: 81/100**"""
    subs, tot = parse(ok)
    assert tot == 81 and subs["Chart Types"] == 18, (subs, tot)
    # trailing explanation after the total is allowed
    parse(ok + "\n\nOverall the chart is a close match with minor style differences.")
    # an identical repeated sub-score inside a section is allowed
    parse(ok.replace("18/20 good", "18/20 good (18/20)"))
    for bad in (ok.replace("81/100", "80/100"), ok.replace("18/20 good", "18/20 or 17/20")):
        try:
            parse(bad)
        except Invalid:
            continue
        raise SystemExit("self-test failed: invalid reply accepted")
    print("self-test ok")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--attempts", type=int, default=3)
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not (a.pairs and a.output):
        ap.error("--pairs and --output are required")
    key = os.environ["OPENAI_API_KEY"]
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    prompt = json.loads(PROMPT.read_text())["instruction"]
    rows, total, n_all, missing = [], 0.0, 0, 0
    for line in a.pairs.open():
        p = json.loads(line)
        n_all += 1
        if not p["exec_ok"]:
            rows.append({"id": p["id"], "status": "exec_failed", "score": 0})
            continue
        score = None
        for t in range(a.attempts):
            try:
                score = parse_reply(call(base, key, a.model, prompt, p["reference"], p["candidate"]))
                break
            except Exception as e:  # invalid / conflicting / network -> retry
                err = type(e).__name__
        if score is None:
            missing += 1
            rows.append({"id": p["id"], "status": "missing:" + err, "score": None})
        else:
            subs, tot = score  # (per-dimension dict, stated total)
            total += tot
            score = {"dims": subs, "total": tot}
            rows.append({"id": p["id"], "status": "ok", "score": score})
    out = {"n": n_all, "missing": missing, "lower_bound": total / n_all, "upper_bound": (total + 100 * missing) / n_all, "rows": rows}
    a.output.write_text(json.dumps(out, indent=1, default=str))
    print({k: out[k] for k in ("n", "missing", "lower_bound", "upper_bound")})


if __name__ == "__main__":
    main()
