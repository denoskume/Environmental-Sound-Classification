"""Environmental Sound Classification — interactive evaluation dashboard."""
import streamlit as st
from app.components import ROOT, read_tables
from app.views import overview, dataset, classification, prompts, analytics, benchmark, live_classification

st.set_page_config(page_title="Environmental Sound Classification", page_icon=":material/audio_file:",
                   layout="wide", initial_sidebar_state="auto")
st.html("<style>" + (ROOT / "app" / "dashboard.css").read_text(encoding="utf-8") + "</style>")

PAGES = {
    "Overview": (overview, ":material/dashboard:"),
    "Dataset": (dataset, ":material/database:"),
    "Live Classification": (live_classification, ":material/play_circle:"),
    "Classification": (classification, ":material/audio_file:"),
    "Prompts": (prompts, ":material/chat:"),
    "Analytics": (analytics, ":material/monitoring:"),
    "Benchmark": (benchmark, ":material/speed:"),
}
slugs = {page.lower(): page for page in PAGES}
selected = slugs.get(st.query_params.get("view", "overview"), "Overview")


def navigate(page: str) -> None:
    """Update the active page through the dashboard query parameter."""
    st.query_params["view"] = page.lower()


with st.sidebar:
    st.html('<div class="esc-brand"><div class="esc-mark">ESC</div>'
            '<strong>Environmental Sound<br>Classification</strong></div>')
    with st.container(key="esc_navigation", gap=None):
        for page, (_, icon) in PAGES.items():
            st.button(page, key=f"esc_nav_{page.lower()}", icon=icon, width="stretch",
                      type="primary" if page == selected else "secondary",
                      on_click=navigate, args=(page,))
    st.html('<div class="esc-foot"><a href="https://github.com/denoskume/Environmental-Sound-Classification" '
            'target="_blank" rel="noopener noreferrer">Project repository ↗</a></div>')

with st.container(key="esc_shell", gap="medium"):
    PAGES[selected][0].render(read_tables())
