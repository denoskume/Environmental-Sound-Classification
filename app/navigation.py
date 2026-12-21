"""Reset the main viewport when the dashboard route changes."""
import streamlit as st


def scroll_to_top(revision: int) -> None:
    """Scroll once for each navigation revision, not for ordinary widget reruns.

    Parameters
    ----------
    revision : int
        Navigation counter used to distinguish page changes from widget reruns.
    """
    # Only the integer navigation revision enters this trusted local script.
    st.html(
        f"""<span hidden></span><script>
        (() => {{
            const revision = {int(revision)};
            if (window.__escScrollRevision === revision) return;
            window.__escScrollRevision = revision;
            const reset = () => {{
                const main = document.querySelector('[data-testid="stMain"]');
                if (main) main.scrollTo({{top: 0, behavior: "instant"}});
                window.scrollTo({{top: 0, behavior: "instant"}});
            }};
            // Wait for the new page's DOM to be committed before resetting.
            requestAnimationFrame(() => requestAnimationFrame(reset));
        }})();
        </script>""",
        unsafe_allow_javascript=True,
    )
