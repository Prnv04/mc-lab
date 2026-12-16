"""Part of smoke_test.sh: signs in with a real browser through HTTPS and checks pages, the live connection and sign-out.

Usage: python deploy/browser_test.py CODE SCREENSHOT_DIR (needs Google Chrome and ``pip install playwright``).
"""

import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

code, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    page = p.chromium.launch(channel="chrome").new_context(ignore_https_errors=True, viewport={"width": 1280, "height": 900}).new_page()
    crashes, sockets = [], []
    page.on("pageerror", lambda e: crashes.append(str(e)))
    page.on("websocket", lambda w: w.on("framereceived", lambda f: sockets.append((w.url, f))))
    page.goto("https://localhost/")
    page.get_by_role("button", name="I have an invite code").click()
    page.get_by_label("Invite code").fill(code)
    page.get_by_label("Username").fill("browser")
    page.get_by_label("Password").fill("only for this test")
    page.get_by_role("button", name="Create account").click()
    expect(page.get_by_role("button", name="Sign out")).to_be_visible(timeout=20_000)
    for name in ("Market", "VR Lab", "Advisor", "Accuracy", "Methodology", "Settings", "Stock"):
        page.get_by_role("link", name=name, exact=True).first.click()
        page.wait_for_timeout(2500)
        page.screenshot(path=out / f"{name.replace(' ', '_')}.png")
    assert sockets and sockets[0][0].startswith("wss://localhost/api/stream"), sockets
    page.set_viewport_size({"width": 375, "height": 812})
    for url in ("/advisor", "/settings", "/market"):
        page.goto("https://localhost" + url)
        page.wait_for_timeout(2500)
        page.screenshot(path=out / f"mobile{url.replace('/', '_')}.png")
        wide = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        assert wide <= 0, f"{url} scrolls sideways by {wide} px on a phone"
    page.get_by_role("button", name="Sign out").click()
    expect(page.get_by_label("Password")).to_be_visible()
    page.screenshot(path=out / "mobile_sign_in.png")
    assert not crashes, crashes
print("ok   browser: sign-up, every page, live connection, phone layout, sign-out")
