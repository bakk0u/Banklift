"""Render a silent recording of actual interface states with Chromium and ffmpeg."""

import os
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=os.getenv("CHROME"))
    p = b.new_page(viewport={"width": 1360, "height": 1000})
    p.goto(Path("BankLift2.html").resolve().as_uri())
    p.add_style_tag(content=".bar i{transition:none} *{cursor:none}")
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "image2pipe",
            "-framerate",
            "10",
            "-vcodec",
            "png",
            "-i",
            "-",
            "-pix_fmt",
            "yuv420p",
            "-vcodec",
            "libx264",
            "-threads",
            "3",
            "-crf",
            "17",
            "-movflags",
            "+faststart",
            "BankLift2.mp4",
        ],
        stdin=subprocess.PIPE,
    )

    def frame(n):
        p.wait_for_timeout(80)
        v = p.screenshot()
        for i in range(n):
            proc.stdin.write(v)

    def go(i):
        p.locator("nav button").nth(i).click()
        p.wait_for_timeout(250)

    frame(48)
    for i in range(12, 51, 2):
        p.locator("input").fill(str(i))
        frame(1)
    frame(22)
    go(2)
    frame(66)
    p.evaluate("window.scrollTo(0,document.documentElement.scrollHeight)")
    frame(42)
    go(3)
    frame(50)
    go(1)
    frame(42)
    p.locator("select").nth(0).select_option("150")
    frame(24)
    p.locator("select").nth(1).select_option("3840")
    frame(28)
    go(4)
    for i in range(1, 21):
        p.locator("input").fill(str(i))
        frame(20 if i == 11 else 5)
    frame(18)
    go(5)
    frame(30)
    p.locator("select").first.select_option("Multichannel")
    frame(25)
    go(0)
    frame(35)
    proc.stdin.close()
    assert proc.wait() == 0
    b.close()
