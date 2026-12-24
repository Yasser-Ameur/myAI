"""Composes the README's hero and the social preview from the captures beside it.

  python make_art.py            (needs Playwright for Python with Chromium, and Pillow)

Reads art.json in this folder. Writes, next to it:
  hero-<theme>.webp      1280 wide, for a dark and a light page
  hero-<theme>@2x.webp   the same at exactly twice the size
  social-preview.png     1280 x 640, for the repository's social preview setting

A window holds a real capture and a terminal holds the saved text of a real run. Only the frame,
the background and the mark are drawn.
"""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent

CSS = """
* { box-sizing: border-box; margin: 0; }
body { font-family: system-ui, "Segoe UI", sans-serif; }
.panel { position: relative; overflow: hidden; width: 1280px; color: var(--text);
  background: radial-gradient(circle at 50% 0%, var(--glow), var(--panel) 68%); }
.item { position: absolute; background: var(--body); border: 1px solid var(--edge); overflow: hidden;
  border-radius: 14px; box-shadow: 0 24px 60px rgb(0 0 0 / .32); }
.item.phone { padding: 7px; border-radius: 34px; }
.item.phone img { border-radius: 27px; }
.item img { display: block; width: 100%; }
.bar { display: flex; align-items: center; gap: 7px; height: 34px; padding: 0 14px; font-size: 13px;
  color: var(--dim); border-bottom: 1px solid var(--edge); }
.bar i { width: 11px; height: 11px; border-radius: 50%; background: var(--edge); }
.bar span { margin-left: 8px; }
pre { font-family: "Cascadia Mono", Consolas, "DejaVu Sans Mono", monospace; line-height: 1.55;
  padding: 18px 22px; white-space: pre; color: var(--text); }
pre b { color: var(--accent); font-weight: 600; }
pre u { color: var(--dim); text-decoration: none; }
"""


def uri(path: Path) -> str:
    kind = {".svg": "svg+xml", ".jpg": "jpeg"}.get(path.suffix, path.suffix[1:])
    return f"data:image/{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"


def terminal_text(path: Path) -> str:
    """A `$ ` line is a command and a `# ` line is a remark; everything else is output."""
    out = []
    for line in path.read_text(encoding="utf-8").rstrip().splitlines():
        safe = html.escape(line)
        if line.startswith("$ "):
            safe = f"<b>$</b> {html.escape(line[2:])}"
        elif line.startswith("# "):
            safe = f"<u>{safe}</u>"
        out.append(safe)
    return "\n".join(out)


def item(spec: dict, theme: str) -> str:
    box = f"left:{spec['x']}px;top:{spec['y']}px;width:{spec['w']}px;"
    if "h" in spec:
        box += f"height:{spec['h']}px;"
    bar = f'<div class="bar"><i></i><i></i><i></i><span>{html.escape(spec["bar"])}</span></div>' if "bar" in spec else ""
    src = HERE / spec["src"].replace("{theme}", theme)
    if spec["type"] == "terminal":
        body = f'<pre style="font-size:{spec.get("size", 15)}px">{terminal_text(src)}</pre>'
    else:
        body = f'<img src="{uri(src)}" alt="">'
    return f'<div class="item {spec["type"]}" style="{box}">{bar}{body}</div>'


def panel(art: dict, theme: str, height: int, body: str) -> str:
    values = ";".join(f"--{key}:{value}" for key, value in art["themes"][theme].items())
    return f'<style>{CSS}</style><div style="{values}"><div class="panel" id="art" style="height:{height}px">{body}</div></div>'


def main() -> None:
    art = json.loads((HERE / "art.json").read_text(encoding="utf-8"))
    hero, social = art["hero"], art["social"]
    title = (
        f'<div style="position:absolute;left:72px;top:{social.get("top", 170)}px;width:{social.get("width", 540)}px">'
        f'<img src="{uri(HERE / art["mark"])}" width="96" height="96" alt="">'
        f'<h1 style="font-size:{social.get("size", 76)}px;letter-spacing:-.03em;margin:20px 0 12px">{html.escape(art["name"])}</h1>'
        f'<p style="font-size:30px;line-height:1.35">{html.escape(art["tagline"])}</p></div>'
    )
    with sync_playwright() as pw:
        browser = pw.chromium.launch()

        def save(markup: str, scale: int, name: str) -> None:
            page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=scale)
            page.set_content(markup)
            page.evaluate("() => Promise.all([...document.images].map(i => i.decode()))")
            image = Image.open(io.BytesIO(page.locator("#art").screenshot())).convert("RGB")
            page.close()
            path = HERE / name
            image.save(path, **({"optimize": True} if path.suffix == ".png" else {"quality": 86, "method": 6}))
            print(f"{name}: {image.width} x {image.height}, {path.stat().st_size} bytes")

        for theme in ("dark", "light"):
            markup = panel(art, theme, hero["height"], "".join(item(spec, theme) for spec in hero["items"]))
            save(markup, 1, f"hero-{theme}.webp")
            save(markup, 2, f"hero-{theme}@2x.webp")
        save(panel(art, "dark", 640, title + "".join(item(spec, "dark") for spec in social["items"])), 1, "social-preview.png")
        browser.close()


if __name__ == "__main__":
    main()
