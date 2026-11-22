"""Smoke test of the Streamlit app with Streamlit's AppTest harness."""
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
DATA = Path(__file__).resolve().parents[1] / "results" / "pick_five_demo.json"


@pytest.mark.skipif(not DATA.exists(), reason="run the pipeline first (make pipeline)")
def test_pick_five_flow():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    reveal = [b for b in at.button if b.label == "Reveal results"][0]
    assert reveal.disabled
    for cb in at.checkbox[:5]:
        cb.check()
    at.run()
    assert at.checkbox[5].disabled          # sixth pick is blocked
    reveal = [b for b in at.button if b.label == "Reveal results"][0]
    assert not reveal.disabled
    reveal.click().run()
    labels = [m.label for m in at.metric]
    assert labels == ["You", "Elo", "My model"]
    assert all(m.value.endswith("/ 5") for m in at.metric)
    [b for b in at.button if b.label == "Reset picks"][0].click().run()
    assert len(at.metric) == 0
