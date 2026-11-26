"""Smoke test for the Streamlit app: every tab renders without an exception."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "ui.py")


def test_app_runs_with_three_tabs():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Seat explorer", "Try a candidate", "How the model works"]


def test_changing_province_updates_seat():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.selectbox[0].set_value("Koshi").run()
    assert not at.exception
    assert at.selectbox[1].value in ("Taplejung", "Bhojpur", "Dhankuta", "Ilam", "Jhapa", "Khotang", "Morang",
                                     "Okhaldhunga", "Panchthar", "Sankhuwasabha", "Solukhumbu", "Sunsari",
                                     "Terhathum", "Udayapur")
