"""Deterministic adoption rule for the length-limit retry (no scores read)."""
from css_refiner import *

def check(b,s,img,lines):
 o={'closed':closed(s),'chars':visible(s),'problem':False}
 try:
  shot=inside(s,b)
  if not shot:o.update(problem=True,issue='white');return o
  page,mm,summary=scan(b,lines)
  o.update(**summary)
  if not page['v'] or summary['html_words']==0:
   o.update(problem=True,issue='body_absent')
  o['proxy']=image_guard(lowres(img),shot,summary)
 except Exception as exc:
  o.update(problem=True,issue='render_'+type(exc).__name__)
 finally:pass
 return o


def choose(browser, base_html, retry_response_html, retry_finish, png, ocr_full, ocr_tiled):
    """Return (html, record). Adopts the retry only if it passes every gate; otherwise keeps base_html."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'adapters'))
    from _webpage import normalize_html_response
    src = normalize_html_response(retry_response_html)
    rec = {"used": False, "why": "not_closed", "retry_sha": H(src.encode()), "finish": retry_finish}
    if retry_finish != "stop" or not closed(src) or not visible(src):
        return base_html, rec
    browser.renew()
    a = check(browser, src, png, ocr_tiled)
    rec["raw_gate"] = a
    if a["problem"]:
        rec["why"] = a.get("issue", "invalid")
        return base_html, rec
    base_info = check(browser, base_html, png, ocr_tiled)
    with Image.open(io.BytesIO(png)) as img:
        w, h0 = img.size
    if a["width"] > 2560 or a["height"] > 2.5 * max(720, 1280 * h0 / w):
        rec["why"] = "extreme_canvas"
        return base_html, rec
    if a["input_words"] >= 8 and a["html_words"] < 3:
        rec["why"] = "missing_body"
        return base_html, rec
    if not base_info["problem"] and (a["recall"] + .06 < base_info["recall"] or a["proxy"] + .025 < base_info["proxy"]):
        rec["why"] = "input_regression"
        return base_html, rec
    adjusted, meta = refine_html(browser, src, png, ocr_full, ocr_tiled)
    assert same(src, adjusted)
    browser.renew()
    final = check(browser, adjusted, png, ocr_tiled)
    if final["problem"] or not final["closed"] or final.get("recall", 0) + .02 < a["recall"]:
        adjusted = src
        rec["why"] = "model_without_styles"
    else:
        rec["why"] = "model_with_styles"
    rec.update(used=True, post_gate=final, post=meta, structure_preserved=same(src, adjusted))
    return adjusted, rec
