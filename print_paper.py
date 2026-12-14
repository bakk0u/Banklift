import os
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=os.getenv("CHROME"))
    p = b.new_page()
    p.goto(Path("paper.html").resolve().as_uri())
    p.emulate_media(media="print")
    gaps = p.eval_on_selector_all(
        "footer",
        "es=>es.map(e=>Math.round(e.getBoundingClientRect().top-e.previousElementSibling.getBoundingClientRect().bottom))",
    )
    print(gaps)
    assert min(gaps) > 5
    p.pdf(path="BankLift2.pdf", prefer_css_page_size=True, print_background=True)
    b.close()
