"""Test the Streamlit classification button with a real recording.

Usage
-----
    python scripts/check_live_app.py

Inputs
------
The repository must contain a WAV under model-check. The test loads the
inference model and runs without a separate browser server.

Workflow
--------
Run check_model.py first. Inject a WAV into Streamlit AppTest and exercise
custom labels and a custom template through the application.

Outputs
-------
Write model-check/live_app_predictions.csv. Verify all nine results, the
displayed charts and descending finite cosine scores.
"""
from pathlib import Path
from io import BytesIO
from unittest.mock import patch
import json

import numpy as np
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Run an in-process upload and check predictions for three labels and three
    strategies.

    Notes
    -----
    Write model-check/live_app_predictions.csv. Verify all nine results, the
    displayed charts and descending finite cosine scores.
    """
    source = next((ROOT / "model-check").glob("*.wav"))
    upload = BytesIO(source.read_bytes())
    upload.name = "test_recording.wav"
    with patch("streamlit.file_uploader", return_value=[upload]):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=600)
        app.query_params["view"] = "live classification"
        app.run()
        assert not app.exception
        app.radio(key="live_class_mode").set_value("Custom labels").run()
        app.text_area(key="live_custom_classes").set_value("dog barking\nrain\ncar engine").run()
        app.text_area(key="live_custom_prompts").set_value("a nearby recording of {}").run()
        app.button(key="live_run").click().run()
        assert not app.exception, [item.value for item in app.exception]
        assert not app.error, [item.value for item in app.error]
        result = app.session_state["live_result"]
        assert len(app.get('plotly_chart')) == 4
        assert len(result) == 9
        assert result.strategy.nunique() == 3
        assert set(result.predicted_class) == {"dog barking", "rain", "car engine"}
        assert "custom_1" in set(result.strategy)
        assert np.isfinite(result.similarity).all()
        assert result.similarity.abs().le(1 + 1e-6).all()
        assert all(group.similarity.is_monotonic_decreasing for _, group in result.groupby("strategy"))
        result.to_csv("model-check/live_app_predictions.csv", index=False)
        print(json.dumps({"live_app": "passed", "strategies": 3, "ranked_results": len(result)}))


if __name__ == "__main__":
    main()
