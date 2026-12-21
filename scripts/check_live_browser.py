"""Inspect live classification charts at three screen widths.

Usage
-----
    python scripts/check_live_browser.py

Inputs
------
Run check_model.py first to supply a WAV in model-check. The application
must be able to run CLAP inference.

Workflow
--------
Start Streamlit on port 8501 and install Playwright Chromium. Upload a
recording, classify it against five custom labels and inspect each chart
pair at widths of 1365, 1280 and 390 pixels.

Outputs
-------
Write chart screenshots under live-browser-review. Misaligned, clipped or
overlapping chart content fails the check.
"""
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "live-browser-review"
URL = "http://127.0.0.1:8501/?view=live%20classification"
PAIR_KEYS = ("live_audio_preview_signal", "live_sensitivity")


def check_pair(page, key: str, stacked: bool) -> None:
    """Inspect chart axes, plotting area and label collisions.

    Parameters
    ----------
    page : Page
        Playwright page connected to the running Streamlit application.
    key : str
        Key suffix identifying the Streamlit pair container.
    stacked : bool
        Expect the second card below the first on narrow screens.

    Raises
    ------
    AssertionError
        Card geometry, axis orientation or label spacing fails the check.
    """
    pair = page.locator(f".st-key-esc_pair_{key}")
    plots = pair.locator(".js-plotly-plot")
    expect(plots).to_have_count(2)
    cards = pair.locator('[data-testid="stColumn"]')
    expect(cards).to_have_count(2)
    first, second = [card.bounding_box() for card in cards.all()]
    if stacked:
        assert second["y"] >= first["y"]+first["height"]-2, (key, first, second)
    else:
        assert abs(first["height"]-second["height"]) <= 2, (key, first, second)
        assert abs(first["y"]-second["y"]) <= 2 and second["x"] > first["x"]
    for plot in plots.all():
        layout = plot.evaluate("""el => ({
            height: el.layout.height,
            xAngle: el.layout.xaxis.tickangle,
            yAngle: el.layout.yaxis.tickangle,
            plotWidth: el._fullLayout._size.w,
            plotHeight: el._fullLayout._size.h
        })""")
        assert layout["height"] == 460
        assert layout["xAngle"] == layout["yAngle"] == 0
        assert layout["plotWidth"] > 70 and layout["plotHeight"] > 150, layout
        issues = plot.evaluate("""el => {
            const box = el.getBoundingClientRect();
            const groups = ['.xtick text', '.ytick text', '.xtitle', '.ytitle'];
            const visible = sel => [...el.querySelectorAll(sel)].filter(t => t.textContent.trim());
            const outside = groups.flatMap(visible).filter(t => {
                const r = t.getBoundingClientRect();
                return r.left < box.left-2 || r.right > box.right+2 ||
                    r.top < box.top-2 || r.bottom > box.bottom+2;
            }).map(t => t.textContent);
            const overlaps = (a,b) => a.left < b.right-1 && a.right > b.left+1 &&
                a.top < b.bottom-1 && a.bottom > b.top+1;
            const collisions = [];
            for (const [ticks,title] of [['.xtick text','.xtitle'],['.ytick text','.ytitle']]) {
                const labels = visible(ticks), titles = visible(title);
                for (let i=0;i<labels.length;i++) {
                    const a=labels[i].getBoundingClientRect();
                    for (const b of [...labels.slice(i+1),...titles]) {
                        if (overlaps(a,b.getBoundingClientRect())) collisions.push([labels[i].textContent,b.textContent]);
                    }
                }
            }
            return {outside,collisions};
        }""")
        assert not issues["outside"] and not issues["collisions"], (key, issues)


def main() -> None:
    """Run live classification once and inspect the same predictions at each
    viewport.

    Notes
    -----
    Write chart screenshots under live-browser-review. Misaligned, clipped or
    overlapping chart content fails the check.
    """
    OUT.mkdir(exist_ok=True)
    source = next((ROOT / "model-check").glob("*.wav"))
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width":1365,"height":900})
        page.goto(URL)
        page.get_by_role("heading",name="Live Classification",exact=True).wait_for(timeout=60000)
        page.locator('input[type="file"]').set_input_files(str(source))
        page.get_by_role("heading",name="Audio preview",exact=True).wait_for(timeout=60000)
        page.get_by_text("Custom labels",exact=True).click()
        page.get_by_label("One class per line").fill("dog barking\nrain\ncar engine\nkeyboard typing\nbreathing")
        page.get_by_label("One class per line").press("Tab")
        page.get_by_role("button",name="Run classification",exact=True).click(timeout=60000)
        page.get_by_role("heading",name="Inference results",exact=True).wait_for(timeout=600000)
        for width in (1365,1280,390):
            page.set_viewport_size({"width":width,"height":900})
            for key in PAIR_KEYS:
                pair=page.locator(f".st-key-esc_pair_{key}")
                pair.locator(".js-plotly-plot").nth(1).wait_for(timeout=60000)
                page.wait_for_timeout(1000)
                check_pair(page,key,width==390)
                pair.screenshot(path=str(OUT / f"{key}-{width}.png"))
            expect(page.get_by_test_id("stException")).to_have_count(0)
            print(f"PASS: live chart layout at {width}px")
        browser.close()


if __name__ == "__main__":
    main()
