"""Smoke test for the Streamlit app: every tab renders without an exception."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "ui.py")


def test_app_runs_and_shows_2082_drop():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Seats"] == "165"
    assert metrics["Top pick won (2082)"] == "10%"


def test_changing_province_updates_seat():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.selectbox[0].set_value("Koshi").run()
    assert not at.exception
    assert at.selectbox[1].value in ("Taplejung", "Bhojpur", "Dhankuta", "Ilam", "Jhapa", "Khotang", "Morang",
                                     "Okhaldhunga", "Panchthar", "Sankhuwasabha", "Solukhumbu", "Sunsari",
                                     "Terhathum", "Udayapur")
