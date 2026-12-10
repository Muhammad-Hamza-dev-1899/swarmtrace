"""Generate the SwarmTrace logo, README banner and social-preview image.

Usage::

    python scripts/make_brand_assets.py            # SVGs only (no extra dependencies)
    python scripts/make_brand_assets.py --png      # also render PNGs with Playwright

Everything is drawn from a seeded layout, so the artwork is reproducible: three tight, densely
linked "swarms" in the cluster colours used by the report, against a sparse grey background of
organic accounts.
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "img"

BG = "#0f1115"
BG2 = "#171a21"
INK = "#e8eaed"
MUTED = "#9aa0a6"
GREY = "#4a4f57"
COLORS = ("#338ced", "#e76624", "#00a888")
FONT = "'Inter','Segoe UI',Helvetica,Arial,sans-serif"


def swarm_layout(
    rng: random.Random,
    x0: float,
    y0: float,
    w: float,
    h: float,
    scale: float = 1.0,
    spread: float = 1.0,
    centres: list[tuple[float, float]] | None = None,
) -> tuple[list[tuple[float, float, str, float]], list[tuple[int, int, str, float]]]:
    """Seeded nodes and edges: three coordinated clusters plus sparse organic background."""
    nodes: list[tuple[float, float, str, float]] = []
    edges: list[tuple[int, int, str, float]] = []
    centres = centres or [(0.30, 0.42), (0.70, 0.30), (0.58, 0.74)]
    for (cx, cy), color in zip(centres, COLORS, strict=True):
        start = len(nodes)
        n = 14
        for _ in range(n):
            ang = rng.uniform(0, 2 * math.pi)
            rad = abs(rng.gauss(0, 0.085 * spread))
            nodes.append(
                (
                    x0 + w * (cx + rad * math.cos(ang) * 0.85),
                    y0 + h * (cy + rad * math.sin(ang) * 1.5),
                    color,
                    rng.uniform(3.2, 5.2) * scale,
                )
            )
        for i in range(start, start + n):
            for j in range(i + 1, start + n):
                if rng.random() < 0.33:
                    edges.append((i, j, color, 0.55))
    org_start = len(nodes)
    for _ in range(46):
        nodes.append(
            (
                x0 + w * rng.uniform(0.02, 0.98),
                y0 + h * rng.uniform(0.04, 0.96),
                GREY,
                rng.uniform(2.0, 3.4) * scale,
            )
        )
    for i in range(org_start, len(nodes)):
        j = rng.randrange(org_start, len(nodes))
        if i != j and math.dist(nodes[i][:2], nodes[j][:2]) < 0.35 * w:
            edges.append((i, j, GREY, 0.35))
    return nodes, edges


def graph_svg(nodes, edges, stroke: float = 1.0) -> str:
    parts = [
        f'<line x1="{nodes[a][0]:.1f}" y1="{nodes[a][1]:.1f}" x2="{nodes[b][0]:.1f}" '
        f'y2="{nodes[b][1]:.1f}" stroke="{c}" stroke-opacity="{o}" stroke-width="{stroke}"/>'
        for a, b, c, o in edges
    ]
    parts += [
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{c}" stroke="{BG}" '
        f'stroke-width="{1.5 * stroke:.1f}"/>'
        for x, y, c, r in nodes
    ]
    return "\n    ".join(parts)


def logo_mark(cx: float, cy: float, size: float) -> str:
    """Hexagonal 'swarm' mark: six linked nodes around a highlighted centre."""
    r = size * 0.36
    pts = [
        (
            cx + r * math.cos(math.pi / 6 + k * math.pi / 3),
            cy + r * math.sin(math.pi / 6 + k * math.pi / 3),
        )
        for k in range(6)
    ]
    colors = [COLORS[k % 3] for k in range(6)]
    lines = []
    for k in range(6):
        x1, y1 = pts[k]
        x2, y2 = pts[(k + 1) % 6]
        lines.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{INK}" '
            f'stroke-opacity="0.35" stroke-width="{size * 0.03:.1f}"/>'
        )
        lines.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{colors[k]}" '
            f'stroke-opacity="0.8" stroke-width="{size * 0.035:.1f}"/>'
        )
    dots = [
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{size * 0.085:.1f}" fill="{c}" stroke="{BG}" '
        f'stroke-width="{size * 0.025:.1f}"/>'
        for (x, y), c in zip(pts, colors, strict=True)
    ]
    centre = (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{size * 0.13:.1f}" fill="{INK}" stroke="{BG}" '
        f'stroke-width="{size * 0.03:.1f}"/>'
    )
    return "\n    ".join([*lines, *dots, centre])


def logo_svg() -> str:
    s = 256
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {s} {s}" width="{s}" height="{s}" role="img" aria-label="SwarmTrace logo">
  <rect width="{s}" height="{s}" rx="56" fill="{BG}"/>
  <rect x="4" y="4" width="{s - 8}" height="{s - 8}" rx="52" fill="none" stroke="#2a2f38" stroke-width="2"/>
  <g>
    {logo_mark(s / 2, s / 2, s * 0.9)}
  </g>
</svg>
"""


def banner_svg(width: int = 1280, height: int = 320, tagline_size: int = 22) -> str:
    rng = random.Random(42)
    gx, gw = width * 0.50, width * 0.48
    nodes, edges = swarm_layout(rng, gx, 18, gw, height - 36)
    title_y = height * 0.47
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="SwarmTrace: explainable detection of coordinated inauthentic behaviour">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="{BG2}"/>
      <stop offset="1" stop-color="{BG}"/>
    </linearGradient>
    <radialGradient id="glow" cx="0.74" cy="0.5" r="0.45">
      <stop offset="0" stop-color="#338ced" stop-opacity="0.16"/>
      <stop offset="1" stop-color="#338ced" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect width="{width}" height="{height}" rx="18" fill="url(#bg)"/>
  <rect width="{width}" height="{height}" rx="18" fill="url(#glow)"/>
  <g>
    {graph_svg(nodes, edges)}
  </g>
  <g>
    {logo_mark(width * 0.075, title_y - 12, height * 0.36)}
  </g>
  <text x="{width * 0.14:.0f}" y="{title_y:.0f}" font-family="{FONT}" font-size="64" font-weight="800" fill="{INK}" letter-spacing="-1">Swarm<tspan fill="#338ced">Trace</tspan></text>
  <text x="{width * 0.14:.0f}" y="{title_y + 42:.0f}" font-family="{FONT}" font-size="{tagline_size}" fill="{MUTED}">Explainable detection of coordinated inauthentic behaviour</text>
  <g font-family="{FONT}" font-size="15" fill="{INK}">
    {_pills(width * 0.14, title_y + 78, ["temporal", "content", "entities", "profile"])}
  </g>
</svg>
"""


def _pills(x: float, y: float, labels: list[str]) -> str:
    out = []
    colors = [*COLORS, "#d28e05"]
    for label, color in zip(labels, colors, strict=True):
        w = 18 + 8.6 * len(label)
        out.append(
            f'<rect x="{x:.0f}" y="{y - 17:.0f}" width="{w + 14:.0f}" height="26" rx="13" '
            f'fill="{color}" fill-opacity="0.14" stroke="{color}" stroke-opacity="0.6"/>'
            f'<circle cx="{x + 13:.0f}" cy="{y - 4:.0f}" r="4" fill="{color}"/>'
            f'<text x="{x + 23:.0f}" y="{y + 1:.0f}">{label}</text>'
        )
        x += w + 24
    return "\n    ".join(out)


def social_svg() -> str:
    """1280×640 GitHub social preview (banner layout with more vertical room)."""
    width, height = 1280, 640
    rng = random.Random(7)
    nodes, edges = swarm_layout(
        rng,
        40,
        40,
        width - 80,
        height - 80,
        scale=1.3,
        spread=0.5,
        centres=[(0.13, 0.30), (0.87, 0.32), (0.80, 0.82)],
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">
  <defs>
    <radialGradient id="glow" cx="0.5" cy="0.5" r="0.6">
      <stop offset="0" stop-color="{BG}" stop-opacity="0.92"/>
      <stop offset="0.55" stop-color="{BG}" stop-opacity="0.75"/>
      <stop offset="1" stop-color="{BG}" stop-opacity="0.15"/>
    </radialGradient>
  </defs>
  <rect width="{width}" height="{height}" fill="{BG}"/>
  <g opacity="0.85">
    {graph_svg(nodes, edges, stroke=1.3)}
  </g>
  <rect width="{width}" height="{height}" fill="url(#glow)"/>
  <g>
    {logo_mark(width / 2, 210, 170)}
  </g>
  <text x="{width / 2}" y="370" text-anchor="middle" font-family="{FONT}" font-size="88" font-weight="800" fill="{INK}" letter-spacing="-2">Swarm<tspan fill="#338ced">Trace</tspan></text>
  <text x="{width / 2}" y="426" text-anchor="middle" font-family="{FONT}" font-size="30" fill="{MUTED}">Explainable detection of coordinated inauthentic behaviour</text>
  <text x="{width / 2}" y="486" text-anchor="middle" font-family="{FONT}" font-size="22" fill="{INK}" fill-opacity="0.8">4 signals · Louvain clusters · evidence cards · offline &amp; deterministic</text>
</svg>
"""


def render_png(svg_path: Path, png_path: Path, width: int, height: int) -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": height})
        page.set_content(
            f"<html><body style='margin:0;background:{BG}'>{svg_path.read_text()}</body></html>"
        )
        page.screenshot(path=str(png_path), clip={"x": 0, "y": 0, "width": width, "height": height})
        browser.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--png", action="store_true", help="Also render PNGs (needs Playwright).")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    assets = {
        "logo.svg": (logo_svg(), 256, 256),
        "banner.svg": (banner_svg(), 1280, 320),
        "social-preview.svg": (social_svg(), 1280, 640),
    }
    for name, (svg, w, h) in assets.items():
        path = OUT / name
        path.write_text(svg, encoding="utf-8")
        print(path)
        if args.png:
            png = path.with_suffix(".png")
            render_png(path, png, w, h)
            print(png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
