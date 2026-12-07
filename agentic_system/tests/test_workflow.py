"""End-to-end tests of the whole pipeline and its backend integration.
The LLM is faked, so no API key and no quota are used."""
import pytest
from fastapi.testclient import TestClient

from shared.schemas import GreenOpsAnalysisResponse

from agentic_system import config
from agentic_system.tests.test_reporting import FakeLLM, ML
from agentic_system.workflow import run_greenops_pipeline


@pytest.fixture
def fake_llm(monkeypatch):
    llm = FakeLLM()
    monkeypatch.setattr(config, "get_llm", lambda: llm)
    return llm


def test_pipeline_end_to_end(fake_llm):
    r = run_greenops_pipeline(ML)
    assert isinstance(r, GreenOpsAnalysisResponse)
    assert fake_llm.calls == 1                       # the only LLM call in the whole pipeline
    assert r.ml_detection.actual_kwh == 450.0
    assert [s.step_number for s in r.investigation_steps] == [1, 2, 3, 4, 5]
    assert r.evidence.confirmed_findings_en and r.evidence.possible_explanations_en


def test_backend_analyze_uses_the_agentic_path(fake_llm):
    from backend.main import app
    resp = TestClient(app).post("/analyze", json={"ml_data": ML.model_dump(), "use_cache": False})
    assert resp.status_code == 200
    assert fake_llm.calls == 1          # the LLM was used => our pipeline answered, not the fallback


def test_backend_falls_back_when_the_llm_is_down(monkeypatch):
    class Broken(FakeLLM):
        def invoke(self, messages):
            self.calls += 1
            raise RuntimeError("API down")
    broken = Broken()
    monkeypatch.setattr(config, "get_llm", lambda: broken)
    from backend.main import app
    resp = TestClient(app).post("/analyze", json={"ml_data": ML.model_dump(), "use_cache": False})
    assert resp.status_code == 200                                # backend fallback answered
    assert broken.calls == config.LLM_MAX_ATTEMPTS                # we tried, failed, then fell back
    assert resp.json()["anomaly_type"] in {"TRUE_OPERATIONAL_OUTLIER", "SEASONAL_PEAK"}