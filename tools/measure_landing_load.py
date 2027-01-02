"""What loading Python as the front page opens costs a visitor: bytes, and smoothness of scrolling.

    python tools/measure_landing_load.py

The front page (docs/index.html) starts loading Pyodide, numpy, scipy,
matplotlib, and sonore once the page itself has loaded, unless the browser
asks to save data. This script serves docs/ locally, opens the page in
headless Chromium (Pyodide comes from its CDN and sonore from PyPI, so it
needs the network), scrolls the page up and down one animation frame at a
time for the first 12 s, and reports:

- the bytes the page fetched, in all and from outside the site;
- the time between animation frames while Python loads (a frame over 50 ms
  is a visible stutter), and the long tasks (over 50 ms) on the page's thread;
- when sonore was ready, from the page's own status line.

It runs each case with the browser reporting Save-Data (nothing loads until
Run, the baseline) and without, each at normal speed and with the page's
thread slowed 4 times (Chrome's CPU throttling, which does not slow the
worker that loads Python). Headless Chromium on a server draws without a GPU,
so a laptop or phone may differ.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

DOCS = Path(__file__).parent.parent / "docs"
PORT = 8770
SCROLL_SECONDS = 12

SCROLL = """async (seconds) => {
  const gaps = [], long = []; let last = performance.now();
  new PerformanceObserver((list) => list.getEntries().forEach((entry) => long.push(entry.duration)))
    .observe({ type: "longtask" });
  const end = last + seconds * 1000; let direction = 1;
  await new Promise((done) => { const step = (now) => { gaps.push(now - last); last = now;
      scrollBy(0, 40 * direction);
      if (scrollY + innerHeight >= document.body.scrollHeight - 2) direction = -1;
      if (scrollY <= 0) direction = 1;
      if (now < end) requestAnimationFrame(step); else done(); };
    requestAnimationFrame(step); });
  return { frames: gaps.length, longest_frame_ms: Math.max(...gaps),
           frames_over_50_ms: gaps.filter((g) => g > 50).length, long_tasks: long.length };
}"""


def measure(browser, save_data: bool, slowdown: int) -> dict:
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    if save_data:
        connection = "{ value: { saveData: true, effectiveType: '4g' } }"
        context.add_init_script(f"Object.defineProperty(navigator, 'connection', {connection});")
    page = context.new_page()
    fetched = {"all": 0, "outside": 0}

    def count(request):
        sizes = request.sizes()
        size = sizes["responseBodySize"] + sizes["responseHeadersSize"]
        fetched["all"] += size
        if f"localhost:{PORT}" not in request.url:
            fetched["outside"] += size

    context.on("requestfinished", count)
    if slowdown > 1:
        context.new_cdp_session(page).send("Emulation.setCPUThrottlingRate", {"rate": slowdown})
    page.goto(f"http://localhost:{PORT}/index.html", wait_until="load")
    scrolling = page.evaluate(SCROLL, SCROLL_SECONDS)
    status = "(waits for Run)"
    if not save_data:
        status_text = "document.getElementById('status').textContent"
        page.wait_for_function(f"{status_text}.includes('ready')", timeout=180_000)
        status = page.evaluate(status_text)
    page.wait_for_timeout(1000)
    context.close()
    return {
        "save_data": save_data,
        "page_thread_slowdown": slowdown,
        **scrolling,
        "MB_fetched": round(fetched["all"] / 1e6, 1),
        "MB_from_outside": round(fetched["outside"] / 1e6, 1),
        "status": status,
    }


def main() -> None:
    server = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(PORT), "-d", str(DOCS)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(1)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            for save_data, slowdown in [(True, 1), (False, 1), (True, 4), (False, 4)]:
                print(json.dumps(measure(browser, save_data, slowdown)))
            browser.close()
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
