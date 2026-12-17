"""Browser regression suite for the v2 map interactions.

Verifies the whole map contract at once — a change to any one of these must
not break the others:
  1. Zoom in / Zoom out / Reset buttons change and restore axis ranges.
  2. Scroll wheel zooms (plotly scrollZoom config).
  3. Lasso selection updates the selection caption (gallery follows).
  4. Clear selection empties it and rebuilds the chart.

Run with a playwright-enabled interpreter (system Chrome):
    /tmp/pwenv/bin/python tests/browser_regression.py
"""
import math
import re
import sys

from playwright.sync_api import sync_playwright

URL = "http://localhost:8502"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FAILS = []


def check(name, cond, detail=""):
    print(("  ok  " if cond else " FAIL ") + name + ("" if cond else f" {detail}"))
    if not cond:
        FAILS.append(name)


def ranges(page):
    return page.evaluate("""() => {
        const gd = document.querySelector('.js-plotly-plot');
        return {x: gd._fullLayout.xaxis.range.slice(),
                y: gd._fullLayout.yaxis.range.slice()};
    }""")


def span(r):
    return r["x"][1] - r["x"][0]


def click_visible(page, text):
    btns = page.locator('[data-testid="stBaseButton-secondary"]', has_text=text)
    for i in range(btns.count()):
        bb = btns.nth(i).bounding_box()
        if bb and bb["width"] > 0:
            btns.nth(i).click()
            return
    raise RuntimeError(f"no visible button: {text}")


def selected_caption(page):
    m = re.search(r"(\d[\d,]*) selected", page.inner_text("body"))
    return m.group(1) if m else None


with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=CHROME, headless=True)
    page = browser.new_page(viewport={"width": 1680, "height": 1050})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    page.goto(URL)
    page.wait_for_selector(".js-plotly-plot", timeout=90_000)
    # zoom/radius/spread are 2D controls: switch off the 3D map first (3D has
    # no xaxis, so the range wait below must run after the toggle).
    page.get_by_text("3D map").first.click()
    page.wait_for_timeout(2500)
    page.wait_for_function("""() => {
        const gd = document.querySelector('.js-plotly-plot');
        return !!(gd && gd._fullLayout && gd._fullLayout.xaxis.range);
    }""", timeout=90_000)
    page.wait_for_timeout(1200)

    r0 = ranges(page)
    click_visible(page, "Zoom in")
    page.wait_for_timeout(5000)
    r1 = ranges(page)
    check("zoom-in narrows x range", span(r1) < span(r0), (span(r0), span(r1)))

    click_visible(page, "Zoom out")
    page.wait_for_timeout(5000)
    r2 = ranges(page)
    check("zoom-out widens back", span(r2) > span(r1), (span(r1), span(r2)))

    click_visible(page, "Reset view")
    page.wait_for_timeout(5000)
    r3 = ranges(page)
    check("reset restores extent",
          all(abs(a - b) < 1e-6 for a, b in zip(r3["x"], r0["x"])), (r0["x"], r3["x"]))

    # --- scroll wheel zoom ---
    box = page.evaluate("""() => {
        const r = document.querySelector('.js-plotly-plot').getBoundingClientRect();
        return {x: r.x, y: r.y, w: r.width, h: r.height};
    }""")
    page.mouse.move(box["x"] + box["w"] / 2, box["y"] + box["h"] / 2)
    page.mouse.wheel(0, -600)
    page.wait_for_timeout(2500)
    r4 = ranges(page)
    check("scroll wheel zooms", span(r4) < span(r3), (span(r3), span(r4)))
    click_visible(page, "Reset view")
    page.wait_for_timeout(4000)

    # --- lasso -> selection caption ---
    def lasso():
        box = page.evaluate("""() => {
            const r = document.querySelector('.js-plotly-plot').getBoundingClientRect();
            return {x: r.x, y: r.y, w: r.width, h: r.height};
        }""")
        page.evaluate("() => Plotly.relayout(document.querySelector('.js-plotly-plot'), "
                      "'dragmode', 'lasso')")
        cx, cy = box["x"] + box["w"] * 0.5, box["y"] + box["h"] * 0.5
        rx, ry = box["w"] * 0.18, box["h"] * 0.18
        page.mouse.move(cx + rx, cy)
        page.mouse.down()
        for i in range(1, 25):
            t = i / 24 * 2 * math.pi
            page.mouse.move(cx + rx * math.cos(t), cy + ry * math.sin(t))
        page.mouse.up()
        page.wait_for_timeout(6000)
        return selected_caption(page)

    cap = lasso()
    check("lasso produces selection caption", cap is not None, cap)

    # --- clear selection button ---
    if cap:
        click_visible(page, "Clear selection")
        page.wait_for_timeout(5000)
        check("clear selection removes caption", selected_caption(page) is None,
              selected_caption(page))

    check("no page errors", not errors, errors[:3])
    browser.close()

print()
if FAILS:
    print(f"FAILED: {FAILS}")
    sys.exit(1)
print("BROWSER REGRESSION PASSED")