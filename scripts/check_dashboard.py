"""Review the ESC dashboard in a running browser.

Usage
-----
    python scripts/check_dashboard.py

Inputs
------
The dashboard at http://127.0.0.1:8501 must have access to the recorded
results. A generated WAV exercises the upload interface.

Workflow
--------
Start Streamlit on port 8501. Install Playwright and its Chromium browser.
Visit the report views, inspect PCA and audio controls, then check desktop
and phone layouts.

Outputs
-------
Save captures under dashboard-review. Assertions flag application errors,
navigation problems or inconsistent chart geometry.
"""
from pathlib import Path
from io import BytesIO
import wave
import numpy as np
from playwright.sync_api import sync_playwright

OUT = Path("dashboard-review")
OUT.mkdir(exist_ok=True)
URL = "http://127.0.0.1:8501"
PAGES = ("overview", "dataset", "classification", "prompts", "analytics", "benchmark")


def no_errors(page, view: str) -> None:
    """Check the active view for visible Streamlit exceptions.

    Parameters
    ----------
    page : Page
        Playwright page connected to the running Streamlit application.
    view : str
        Dashboard route included in failure messages and capture names.

    Raises
    ------
    AssertionError
        A Streamlit exception is visible in the selected view.
    """
    errors = page.locator('[data-testid="stException"]')
    assert errors.count() == 0, (view, errors.all_inner_texts())


def pair_bounds(pair) -> list[dict]:
    """Measure the columns of one responsive chart pair.

    Parameters
    ----------
    pair : Locator
        Streamlit container surrounding the two chart cards.

    Returns
    -------
    list of dict
        Left and top coordinates and height in CSS pixels for each column.
    """
    return pair.locator('[data-testid="stColumn"]').evaluate_all(
        "els => els.map(e => {const r=e.getBoundingClientRect();return {x:r.x,y:r.y,h:r.height}})")


def verify_pairs(page, view: str, desktop: bool = True, capture: bool = False) -> None:
    """Check side-by-side or stacked cards throughout a view.

    Parameters
    ----------
    page : Page
        Playwright page connected to the running Streamlit application.
    view : str
        Dashboard route included in failure messages and capture names.
    desktop : bool, optional
        Expect equal heights on one row when True and vertical stacking otherwise.
    capture : bool, optional
        Save images of the inspected chart pairs when True.

    Raises
    ------
    AssertionError
        A pair has the wrong column count or geometry.
    """
    pairs = page.locator('[class*="st-key-esc_pair_"]')
    for i in range(pairs.count()):
        pair = pairs.nth(i)
        pair.locator('[data-testid="stColumn"]').nth(1).wait_for(timeout=60000)
        boxes = pair_bounds(pair)
        assert len(boxes) == 2, (view, boxes)
        if desktop:
            assert abs(boxes[0]["h"]-boxes[1]["h"]) <= 2, (view, boxes)
            assert boxes[1]["x"] > boxes[0]["x"] and abs(boxes[0]["y"]-boxes[1]["y"]) <= 2, (view, boxes)
        else:
            assert boxes[1]["y"] > boxes[0]["y"], (view, boxes)
        if capture:
            pair.screenshot(path=str(OUT / f"{view}-pair-{i+1}.png"))


with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1365, "height": 900})
    for view in PAGES:
        page.goto(f"{URL}/?view={view}")
        page.get_by_role("heading", name=view.title(), exact=True).wait_for(timeout=60000)
        page.locator('[data-testid="stPlotlyChart"]').first.wait_for(timeout=60000)
        # Wait until the final content has rendered before checking card geometry.
        page.wait_for_timeout(1200)
        no_errors(page, view)
        page.screenshot(path=str(OUT / f"{view}.png"))
        verify_pairs(page, view, capture=True)
        if view == "dataset":
            chart = page.locator(".st-key-esc_pair_distribution .js-plotly-plot").nth(1)
            chart.wait_for(timeout=60000)
            assert chart.evaluate("el => el.data.length") == 5
            assert chart.evaluate("el => el._fullData.reduce((n, t) => n + (t._length || t.x.length), 0)") == 2000
            assert chart.evaluate("el => el.layout.xaxis.title.text").startswith("PC1 (")
            assert chart.evaluate("el => el.layout.yaxis.title.text").startswith("PC2 (")
            print("PASS: dataset PCA with 2,000 real coordinates")
    # Reproduce navigation from the bottom of a long section.
    page.goto(f"{URL}/?view=analytics")
    page.get_by_role("heading", name="Analytics", exact=True).wait_for(timeout=60000)
    page.locator('[data-testid="stPlotlyChart"]').nth(5).wait_for(timeout=60000)
    for target in ("Overview", "Dataset", "Classification", "Prompts", "Benchmark", "Live Classification", "Analytics"):
        main = page.get_by_test_id("stMain")
        if main.evaluate("el => el.scrollHeight - el.clientHeight") > 100:
            main.evaluate("el => el.scrollTop = el.scrollHeight")
            page.wait_for_function("document.querySelector('[data-testid=stMain]').scrollTop > 100")
        page.get_by_test_id("stSidebar").get_by_role("button", name=target, exact=True).click()
        page.get_by_role("heading", name=target, exact=True).wait_for(timeout=60000)
        page.wait_for_function("document.querySelector('[data-testid=stMain]').scrollTop <= 2")
        page.wait_for_timeout(500)
        assert main.evaluate("el => el.scrollTop") <= 2, target
        print(f"PASS: navigation resets scroll for {target}")
    main = page.get_by_test_id("stMain")
    main.evaluate("el => el.scrollTop = 500")
    page.get_by_test_id("stSidebar").get_by_role("button", name="Analytics", exact=True).click()
    page.wait_for_function("document.querySelector('[data-testid=stMain]').scrollTop <= 2")
    page.goto(f"{URL}/?view=live%20classification")
    page.get_by_role("heading", name="Live Classification", exact=True).wait_for(timeout=60000)
    page.get_by_role("button", name="Run classification", exact=True).wait_for(timeout=60000)
    assert page.get_by_role("button", name="Run classification", exact=True).is_disabled()
    # Upload a short synthetic test signal; no model is loaded for preview.
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes((10000*np.sin(2*np.pi*440*np.arange(16000)/16000)).astype("<i2").tobytes())
    page.locator('input[type="file"]').set_input_files({"name":"preview.wav","mimeType":"audio/wav","buffer":buffer.getvalue()})
    preview = page.locator(".st-key-esc_pair_live_audio_preview_signal")
    preview.locator(".js-plotly-plot").nth(1).wait_for(timeout=60000)
    page.wait_for_timeout(800)
    verify_pairs(page, "live preview")
    preview.screenshot(path=str(OUT / "live-audio-preview.png"))
    page.get_by_text("Microphone", exact=True).click()
    page.get_by_text("Record a sound (up to 10 seconds)", exact=True).wait_for(timeout=60000)
    page.get_by_text("Custom labels", exact=True).click()
    page.get_by_text("One class per line", exact=True).wait_for(timeout=60000)
    no_errors(page, "live classification")
    page.screenshot(path=str(OUT / "live-classification.png"))
    page.goto(f"{URL}/?view=dataset")
    # Click the visible label rather than the visually hidden checkbox input.
    page.get_by_text("Listen and inspect signal", exact=True).click(timeout=60000)
    signal = page.locator('.st-key-esc_pair_dataset_audio_signal')
    signal.locator('[data-testid="stPlotlyChart"]').nth(1).wait_for(timeout=60000)
    page.locator("audio").first.wait_for(timeout=60000)
    no_errors(page, "dataset audio")
    page.wait_for_timeout(800)
    verify_pairs(page, "dataset-audio")
    signal.screenshot(path=str(OUT / "dataset-signal.png"))
    for width in (1280, 1365):
        page.set_viewport_size({"width": width, "height": 900})
        page.goto(URL)
        page.locator('.st-key-esc_pair_overview [data-testid="stPlotlyChart"]').nth(1).wait_for(timeout=60000)
        page.wait_for_timeout(800)
        verify_pairs(page, "overview")
    page = browser.new_page(viewport={"width": 390, "height": 844})
    page.goto(URL)
    page.locator('.st-key-esc_pair_overview [data-testid="stPlotlyChart"]').nth(1).wait_for(timeout=60000)
    page.wait_for_timeout(800)
    verify_pairs(page, "overview mobile", desktop=False)
    bounds = page.locator('[data-testid="stMainBlockContainer"]').bounding_box()
    assert bounds["x"] < 35 and bounds["width"] >= 350, bounds
    page.screenshot(path=str(OUT / "overview-mobile.png"))
    page.goto(f"{URL}/?view=dataset")
    pca = page.locator(".st-key-esc_pair_distribution .js-plotly-plot").nth(1)
    pca.wait_for(timeout=60000)
    page.wait_for_timeout(800)
    verify_pairs(page, "dataset mobile", desktop=False)
    pca.screenshot(path=str(OUT / "dataset-pca-mobile.png"))
    browser.close()
