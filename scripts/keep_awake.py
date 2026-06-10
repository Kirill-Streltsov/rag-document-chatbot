"""Open each Streamlit Community Cloud app in a headless browser so it doesn't sleep.

Free Streamlit apps go to sleep after a while without visitors, and the next
visitor has to click "wake up" and wait. A plain HTTP request doesn't count as a
visit, so this drives a real browser: it opens each URL, clicks the wake-up
button if the app is asleep, and waits until the app has rendered its title.
Run on a schedule by .github/workflows/keep-awake.yml.

    pip install playwright && python -m playwright install chromium
    python scripts/keep_awake.py https://<app>.streamlit.app/ [...]
"""

from __future__ import annotations

import re
import sys

from playwright.sync_api import Page, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeout

WAKE_BUTTON = re.compile(r"get this app back up", re.I)
# Waking a sleeping app rebuilds its container, which can take a few minutes.
LOAD_TIMEOUT_MS = 5 * 60 * 1000


def wake(page: Page, url: str) -> str:
    page.goto(url, wait_until="domcontentloaded", timeout=60_000)

    button = page.get_by_role("button", name=WAKE_BUTTON)
    try:
        button.wait_for(timeout=15_000)
    except PlaywrightTimeout:
        status = "awake"
    else:
        button.click()
        status = "woken up"

    # The app itself runs in an iframe; it's up once it has rendered a title.
    app = page.frame_locator('iframe[title="streamlitApp"]')
    title = app.locator('[data-testid="stApp"] h1').first
    title.wait_for(timeout=LOAD_TIMEOUT_MS)
    if app.locator('[data-testid="stException"]').count():
        raise RuntimeError("the app shows an exception")
    return f"{status}: {title.inner_text().strip()}"


def main(urls: list[str]) -> int:
    if not urls:
        print(__doc__)
        return 2
    failed = 0
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for url in urls:
            page = browser.new_page()
            try:
                print(f"ok    {url} ({wake(page, url)})")
            except Exception as e:  # noqa: BLE001 - report every app, then fail the run
                failed += 1
                print(f"FAIL  {url}: {e}")
                page.screenshot(path=f"keep-awake-failure-{failed}.png", full_page=True)
            finally:
                page.close()
        browser.close()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
