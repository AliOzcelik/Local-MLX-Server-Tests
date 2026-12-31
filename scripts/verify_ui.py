"""Optional Playwright check for the generated local HTML (no HTTP server)."""

from pathlib import Path
from playwright.sync_api import sync_playwright
import sys, tempfile

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1270, "height": 900}, offline=True)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(Path(sys.argv[1]).resolve().as_uri())
    assert not errors, errors
    assert page.locator("section:visible").count() == 1
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as snap:
        page.screenshot(path=snap.name)
        print(snap.name)
    for i, b in enumerate(page.locator("nav button").all()):
        b.click()
        assert page.locator(f"#s{i+1}").is_visible()
    for b in page.locator(".cell").all():
        b.click()
        assert page.locator("#model").evaluate("(e)=>e.selectedIndex") == int(b.get_attribute("data-m"))
        assert page.locator("#question").inner_text()
    if page.locator("#filter").is_visible():
        selector = page.locator("#subset")
        selector.select_option(index=3)
        assert page.locator(".over tr:visible").count() == 3
        selector.select_option("all")
    page.set_viewport_size({"width": 390, "height": 820})
    assert page.evaluate("document.body.scrollWidth<=innerWidth")
    assert not errors, errors
    print("OK", page.locator(".cell").count(), "cells")
    browser.close()
