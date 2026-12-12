"""Exercise the actual Streamlit inference button with the installed CLAP model."""
from pathlib import Path
import json

import numpy as np
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Run one dataset recording across all ten prompts and verify ranked results."""
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=600)
    app.query_params["view"] = "live classification"
    app.run()
    assert not app.exception
    app.button(key="live_run").click().run()
    assert not app.exception, [item.value for item in app.exception]
    assert not app.error, [item.value for item in app.error]
    result = app.session_state["live_result"]
    assert len(result) == 100
    assert result.strategy.nunique() == 10
    assert result.groupby("strategy").predicted_class.nunique().eq(10).all()
    assert np.isfinite(result.similarity).all()
    assert result.similarity.abs().le(1 + 1e-6).all()
    assert all(group.similarity.is_monotonic_decreasing for _, group in result.groupby("strategy"))
    result.to_csv("model-check/live_app_predictions.csv", index=False)
    print(json.dumps({"live_app": "passed", "strategies": 10, "ranked_results": len(result)}))


if __name__ == "__main__":
    main()
