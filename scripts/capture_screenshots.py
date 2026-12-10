"""Capture dashboard screenshots into docs/img with headless Chromium (Playwright).

Usage::

    pip install -e '.[screenshots]' && playwright install chromium
    python scripts/capture_screenshots.py          # PNG screenshots
    python scripts/capture_screenshots.py --gif    # ... plus docs/img/demo.gif

Starts the Streamlit dashboard on a spare port, waits for it to render, then saves
``overview.png``, ``network.png``, ``cluster_card.png``, ``investigate.png`` and
``evaluation.png``. With ``--gif`` it also records a short tour of every tab as an animated GIF
(frames are captured at 1440x900 and downscaled with Pillow).
"""

from __future__ import annotations

import argparse
import io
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


class Recorder:
    """Collects downscaled frames from page screenshots and writes an animated GIF."""

    def __init__(self, page: Page, enabled: bool, width: int = 960) -> None:
        self.page, self.enabled, self.width = page, enabled, width
        self.frames: list = []
        self.durations: list[int] = []

    def snap(self, hold_ms: int = 140) -> None:
        if not self.enabled:
            return
        from PIL import Image

        img = Image.open(io.BytesIO(self.page.screenshot())).convert("RGB")
        h = round(img.height * self.width / img.width)
        self.frames.append(img.resize((self.width, h), Image.LANCZOS))
        self.durations.append(hold_ms)

    def hold(self, ms: int) -> None:
        """Repeat the current view: one frame with a long duration."""
        self.snap(ms)

    def save(self, path: Path) -> None:
        if not self.enabled or not self.frames:
            return
        from PIL import Image

        palette_src = self.frames[len(self.frames) // 2].quantize(
            colors=255, method=Image.MEDIANCUT
        )
        frames = [f.quantize(palette=palette_src, dither=Image.Dither.NONE) for f in self.frames]
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=self.durations,
            loop=0,
            optimize=True,
            disposal=1,
        )
        print(path)


def smooth_scroll(page: Page, rec: Recorder, pixels: int, steps: int = 8) -> None:
    """Scroll Streamlit's main container in small steps, recording each one."""
    for _ in range(steps):
        page.mouse.wheel(0, pixels / steps)
        page.wait_for_timeout(120)
        rec.snap(90)


def main() -> int:
    ap = argparse.ArgumentParser(description="Capture dashboard screenshots (and a demo GIF).")
    ap.add_argument("--gif", action="store_true", help="Also record docs/img/demo.gif.")
    args = ap.parse_args()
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
            rec = Recorder(page, args.gif)
            page.goto(URL, wait_until="networkidle")
            page.get_by_text("Clusters flagged").first.wait_for(timeout=120_000)
            page.get_by_text("All clusters by score").wait_for(timeout=60_000)
            page.wait_for_timeout(2500)
            page.screenshot(path=str(OUT / "overview.png"))
            rec.hold(2200)
            page.mouse.move(900, 600)
            smooth_scroll(page, rec, 500)
            rec.hold(1400)

            open_tab(page, "Network")
            frame = page.frame_locator("iframe").first
            frame.locator("#mynetwork canvas").wait_for(timeout=60_000)
            for _ in range(6):  # the force layout settling makes a nice animation
                page.wait_for_timeout(700)
                rec.snap(160)
            page.wait_for_timeout(5000)  # let the force layout settle and fit
            page.screenshot(path=str(OUT / "network.png"))
            rec.hold(2000)

            open_tab(page, "Clusters")
            rec.hold(1800)
            page.mouse.move(900, 600)
            smooth_scroll(page, rec, 700)
            rec.hold(1600)

            open_tab(page, "Investigate")
            page.get_by_text("Strongest links", exact=True).wait_for(timeout=60_000)
            page.wait_for_timeout(2000)
            page.screenshot(path=str(OUT / "investigate.png"))
            rec.hold(2600)

            open_tab(page, "Timeline")
            page.wait_for_timeout(1500)
            rec.hold(1800)

            open_tab(page, "Evaluation")
            sweep = page.get_by_text("Threshold sensitivity").first
            sweep.wait_for(timeout=60_000)
            page.wait_for_timeout(1500)
            rec.hold(1600)
            page.mouse.move(900, 600)
            smooth_scroll(page, rec, 380)
            page.wait_for_timeout(800)
            page.screenshot(path=str(OUT / "evaluation.png"))
            rec.hold(2600)
            rec.save(OUT / "demo.gif")

            page.mouse.wheel(0, -5000)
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
    for name in (
        "overview.png",
        "network.png",
        "cluster_card.png",
        "investigate.png",
        "evaluation.png",
    ):
        print(OUT / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
