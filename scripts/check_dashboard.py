"""Verify the six dashboard pages and equal-height chart cards in Chromium."""
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path("dashboard-review")
OUT.mkdir(exist_ok=True)
URL = "http://127.0.0.1:8501"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1365, "height": 900})
    for view in ("overview", "dataset", "classification", "prompts", "analytics", "benchmark"):
        page.goto(f"{URL}/?view={view}")
        page.get_by_role("heading", name=view.title(), exact=True).wait_for(timeout=60000)
        page.locator('[data-testid="stPlotlyChart"]').first.wait_for(timeout=60000)
        page.screenshot(path=str(OUT / f"{view}.png"), full_page=True)
        errors = page.locator('[data-testid="stException"]')
        assert errors.count() == 0, (view, errors.all_inner_texts())
    # Exercise an actual dataset recording, not an artificial audio fixture.
    page.goto(f"{URL}/?view=dataset")
    page.get_by_role("checkbox", name="Listen and inspect signal").check()
    signal = page.locator('.st-key-esc_pair_dataset_audio_signal')
    signal.locator('[data-testid="stPlotlyChart"]').nth(1).wait_for(timeout=60000)
    assert page.locator("audio").count() >= 1
    assert page.locator('[data-testid="stException"]').count() == 0
    page.screenshot(path=str(OUT / "dataset-signal.png"), full_page=True)
    for width in (1280, 1365):
        page.set_viewport_size({"width": width, "height": 900})
        page.goto(URL)
        pair = page.locator('.st-key-esc_pair_overview')
        pair.locator('[data-testid="stColumn"]').nth(1).wait_for(timeout=60000)
        pair.locator('[data-testid="stPlotlyChart"]').nth(1).wait_for(timeout=60000)
        page.wait_for_timeout(800)
        boxes = pair.locator('[data-testid="stColumn"]').evaluate_all("els => els.map(e => {const r=e.getBoundingClientRect();return {x:r.x,y:r.y,h:r.height}})")
        assert len(boxes) == 2 and abs(boxes[0]["h"]-boxes[1]["h"]) <= 2, boxes
        assert boxes[1]["x"] > boxes[0]["x"] and abs(boxes[0]["y"]-boxes[1]["y"]) <= 2, boxes
    # A new mobile session must start with the sidebar closed.
    page = browser.new_page(viewport={"width": 390, "height": 844})
    page.goto(URL)
    pair = page.locator('.st-key-esc_pair_overview')
    pair.locator('[data-testid="stPlotlyChart"]').nth(1).wait_for(timeout=60000)
    page.wait_for_timeout(800)
    boxes = pair.locator('[data-testid="stColumn"]').evaluate_all("els => els.map(e => {const r=e.getBoundingClientRect();return {x:r.x,y:r.y,h:r.height}})")
    assert boxes[1]["y"] > boxes[0]["y"], boxes
    assert boxes[0]["x"] < 35, boxes
    bounds = page.locator('[data-testid="stMainBlockContainer"]').bounding_box()
    assert bounds["x"] < 35 and bounds["width"] >= 350, bounds
    page.screenshot(path=str(OUT / "overview-mobile.png"), full_page=True)
    browser.close()
