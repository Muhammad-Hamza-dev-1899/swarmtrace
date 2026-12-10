"""Capture dashboard screenshots into docs/img with headless Chromium (Playwright).

Usage::

    pip install -e '.[screenshots]' && playwright install chromium
    python scripts/capture_screenshots.py

Starts the Streamlit dashboard on a spare port, waits for it to render, then saves
``overview.png``, ``network.png`` and ``cluster_card.png``.
"""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "img"
PORT = 8599
URL = f"http://127.0.0.1:{PORT}"


def wait_healthy(timeout: float = 90.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{URL}/_stcore/health", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError("Streamlit did not become healthy in time")


def open_tab(page: Page, name: str) -> None:
    page.get_by_role("tab", name=name).click()
    page.wait_for_timeout(1500)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "dashboard/app.py",
            "--server.port",
            str(PORT),
            "--server.address",
            "127.0.0.1",
            "--server.headless",
            "true",
        ],
        cwd=REPO,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_healthy()
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(
                viewport={"width": 1440, "height": 900},
                device_scale_factor=2,
                color_scheme="dark",
            )
            page.goto(URL, wait_until="networkidle")
            page.get_by_text("Clusters flagged").first.wait_for(timeout=120_000)
            page.get_by_text("All clusters by score").wait_for(timeout=60_000)
            page.wait_for_timeout(2500)
            page.screenshot(path=str(OUT / "overview.png"))

            open_tab(page, "Network")
            frame = page.frame_locator("iframe").first
            frame.locator("#mynetwork canvas").wait_for(timeout=60_000)
            page.wait_for_timeout(9000)  # let the force layout settle and fit
            page.screenshot(path=str(OUT / "network.png"))

            open_tab(page, "Clusters")
            # A tall viewport keeps the whole card on screen (no sticky-header overlap).
            page.set_viewport_size({"width": 1440, "height": 2400})
            card = page.locator("[data-testid='stExpander']:visible").first
            card.wait_for(timeout=60_000)
            page.evaluate("window.scrollTo(0, 0)")
            page.wait_for_timeout(3000)
            card.screenshot(path=str(OUT / "cluster_card.png"))
            browser.close()
    finally:
        proc.terminate()
        proc.wait(timeout=20)
    for name in ("overview.png", "network.png", "cluster_card.png"):
        print(OUT / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
