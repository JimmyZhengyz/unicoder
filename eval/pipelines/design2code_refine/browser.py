"""Offline Chromium page runner (scripts and network disabled; only rick.jpg is served)."""
from _prelude import *
from playwright.sync_api import sync_playwright


class ScreenshotCaptureError(RuntimeError):
    pass


class Runner:
    def __init__(self, rick_jpg, executable_path=None):
        self.rick_bytes = Path(rick_jpg).read_bytes()
        self.exe = executable_path or os.environ.get("PWEXE")
        self.pw = sync_playwright().start()
        self.browser = None
        self.fallbacks = 0
        self.reset()

    def reset(self):
        if self.browser:
            try:
                self.browser.close()
            except Exception:
                pass
        kw = dict(headless=True, args=["--disable-gpu", "--disable-background-networking", "--disable-sync", "--disable-extensions"])
        if self.exe:
            kw["executable_path"] = self.exe
        self.browser = self.pw.chromium.launch(**kw)
        self.version = self.browser.version
        self.context = None
        self.renew()

    def renew(self):
        if self.context:
            try:
                self.context.close()
            except Exception:
                pass
        self.context = self.browser.new_context(viewport={"width": 1280, "height": 720}, java_script_enabled=False,
                                                service_workers="block", accept_downloads=False, offline=True)

        def intercept(route):
            if route.request.url == "https://local.invalid/rick.jpg":
                return route.fulfill(status=200, body=self.rick_bytes, content_type="image/jpeg")
            return route.abort()

        self.context.route("**/*", intercept)
        self.pg = self.context.new_page()
        self.pg.set_default_timeout(12000)

    def load(self, src):
        text = re.sub(r"(?is)(<head\b[^>]*>)", lambda m: m[0] + '<base href="https://local.invalid/">', src, count=1)
        if text == src:
            text = '<base href="https://local.invalid/">' + text
        self.pg.set_content(text, wait_until="domcontentloaded", timeout=15000)
        self.pg.evaluate("async()=>await document.fonts.ready.then(()=>true)")
        wh = self.pg.evaluate("[Math.max(1280,document.documentElement.scrollWidth,document.body?.scrollWidth||0),Math.max(720,document.documentElement.scrollHeight,document.body?.scrollHeight||0)]")
        if max(wh) > 32000 or wh[0] * wh[1] > 32000000:
            raise ScreenshotCaptureError("CPU canvas guard size")
        return wh

    def snap(self):
        try:
            return self.pg.screenshot(full_page=True, animations="disabled", timeout=25000)
        except Exception as e:
            if "Unable to capture screenshot" not in str(e):
                raise
            self.fallbacks += 1
            return self.pg.screenshot(full_page=False, animations="disabled", timeout=25000)

    def close(self):
        try:
            self.browser.close()
        finally:
            self.pw.stop()


def iswhite(png):
    with Image.open(io.BytesIO(png)) as im:
        return all(lo == hi == 255 for lo, hi in im.convert("RGB").getextrema())
