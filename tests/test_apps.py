"""Headless Streamlit sessions (streamlit.testing.v1.AppTest): the apps must render without exceptions with default inputs.
Written without being able to run Streamlit in the authoring session; run in CI (.github/workflows/ci.yml) or locally: pytest tests/test_apps.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from streamlit.testing.v1 import AppTest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def test_app_py_renders():
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]

def test_app_pro_overview_and_turbine_stage():
    at = AppTest.from_file(os.path.join(ROOT, "app_pro.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    at.sidebar.radio[0].set_value("Turbine Stage").run()
    assert not at.exception, [e.value for e in at.exception]
