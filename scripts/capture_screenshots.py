"""Capture UI screenshots from the running app for the README.

Usage: python scripts/capture_screenshots.py
Requires the server running at http://127.0.0.1:8000 and playwright installed.
"""
from __future__ import annotations

import time
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8000"
OUT = Path(__file__).resolve().parent.parent / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)

VIEWPORT = {"width": 1280, "height": 900}


def _search(page, query: str) -> None:
    page.fill("#search-input", query)
    page.click("#search-form button[type=submit]")
    page.wait_for_selector(".result-card", timeout=15000)
    time.sleep(1.2)  # let scores/bars settle


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=2)

        # 1. Landing / empty state
        page.goto(BASE, wait_until="networkidle")
        time.sleep(1.5)
        page.screenshot(path=str(OUT / "01-landing.png"))
        print("saved 01-landing.png")

        # 2. Search results
        _search(page, "suspicious lung nodule")
        page.screenshot(path=str(OUT / "02-results.png"))
        print("saved 02-results.png")

        # 3. Patient detail drawer
        page.click(".result-card")
        page.wait_for_selector("#drawer[aria-hidden=false]", timeout=10000)
        time.sleep(1.5)
        page.screenshot(path=str(OUT / "03-patient-drawer.png"))
        print("saved 03-patient-drawer.png")

        # close drawer
        page.keyboard.press("Escape")
        time.sleep(0.8)

        # 4. Filtered search (DiagnosticReport only)
        page.select_option("#filter-type", "DiagnosticReport")
        _search(page, "kidney failure elevated creatinine")
        page.screenshot(path=str(OUT / "04-filtered-search.png"))
        print("saved 04-filtered-search.png")

        browser.close()


if __name__ == "__main__":
    main()
