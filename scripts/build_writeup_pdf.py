"""Render docs/WRITEUP.md to a compact, one-page PDF (docs/WRITEUP.pdf).

Usage: python scripts/build_writeup_pdf.py
Requires: markdown, playwright (chromium).
"""
from __future__ import annotations

from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "WRITEUP.md"
OUT = ROOT / "docs" / "WRITEUP.pdf"

CSS = """
@page { size: Letter; margin: 0.5in 0.6in; }
* { box-sizing: border-box; }
body {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  color: #1f2937;
  font-size: 9.2px;
  line-height: 1.38;
  margin: 0;
}
h1 { font-size: 17px; margin: 0 0 2px; color: #111827; }
h2 {
  font-size: 11px; margin: 9px 0 3px; color: #1d4ed8;
  border-bottom: 1px solid #dbeafe; padding-bottom: 2px;
}
p { margin: 3px 0; }
ul, ol { margin: 3px 0 3px 0; padding-left: 16px; }
li { margin: 1.5px 0; }
strong { color: #111827; }
code {
  font-family: "SF Mono", Menlo, monospace; font-size: 8.4px;
  background: #f1f5f9; padding: 0 3px; border-radius: 3px; color: #0f172a;
}
table { border-collapse: collapse; width: 100%; margin: 4px 0; font-size: 8.6px; }
th, td { border: 1px solid #e2e8f0; padding: 3px 6px; text-align: left; vertical-align: top; }
th { background: #eff6ff; color: #1e3a8a; font-weight: 600; }
.byline { color: #6b7280; font-size: 9px; margin: 0 0 4px; }
"""

def main() -> None:
    text = SRC.read_text(encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "sane_lists"])
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{CSS}</style></head>
<body>{body}</body></html>"""

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content(html, wait_until="networkidle")
        page.pdf(
            path=str(OUT),
            format="Letter",
            print_background=True,
            margin={"top": "0.5in", "bottom": "0.5in", "left": "0.6in", "right": "0.6in"},
        )
        browser.close()
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
