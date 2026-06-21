"""One-off: capture a screenshot of the running demo (showing flagged output).

Not part of the app — a dev helper to regenerate app/demo-screenshot.png.
Requires: playwright + chromium, and the demo running on --url.
"""
import sys
from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860"
OUT = sys.argv[2] if len(sys.argv) > 2 else "app/demo-screenshot.png"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 900, "height": 1100},
                            device_scale_factor=2)
    page.goto(URL, wait_until="networkidle")
    # Click "Check bill" so the screenshot shows the flagged-error output.
    page.get_by_role("button", name="Check bill").click()
    page.wait_for_selector("div.flag")
    page.screenshot(path=OUT, full_page=True)
    browser.close()
print(f"saved {OUT}")
