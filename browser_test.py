"""Run separately with Playwright and Chromium."""

import os
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=os.getenv("CHROME"))
    for width in [1380, 390]:
        p = b.new_page(viewport={"width": width, "height": 960})
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.goto(Path("BankLift2.html").resolve().as_uri())
        p.wait_for_timeout(350)
        assert not errors, errors
        for i in range(6):
            p.locator("nav button").nth(i).click()
            p.wait_for_timeout(300)
            if width > 500 and os.getenv("CAPTURE"):
                p.screenshot(path=f"screen{i}.png")
            assert p.evaluate("document.documentElement.scrollWidth<=innerWidth"), i
            if i == 0:
                p.locator("input").fill("50")
                assert "3,089" in p.inner_text("body")
            if i == 1:
                p.locator("select").first.select_option("50")
            if i == 2:
                p.locator("select").first.select_option("visit")
            if i == 3:
                p.locator("select").first.select_option("Bank")
            if i == 4:
                p.locator("section button").click()
                p.wait_for_timeout(1050)
                assert "Batch 12" in p.inner_text("body")
            if i == 5:
                p.locator("select").first.select_option("Phone")
            assert not errors, errors
        print(width, "ok")
    b.close()
