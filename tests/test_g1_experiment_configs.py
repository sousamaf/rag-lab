from pathlib import Path

from rag_lab.config import load_settings

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "experiments" / "g1" / "configs"


def test_g1_configs_differ_only_by_multi_query_switch(monkeypatch):
    monkeypatch.setenv("G1_DATABASE_URL", "postgresql://rag:rag@localhost:5432/test_g1")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    baseline = load_settings(CONFIGS / "baseline.yaml").model_dump()
    multi_query = load_settings(CONFIGS / "multi_query.yaml").model_dump()

    assert baseline["modules"]["multi_query"]["enabled"] is False
    assert multi_query["modules"]["multi_query"]["enabled"] is True
    baseline["modules"]["multi_query"]["enabled"] = None
    multi_query["modules"]["multi_query"]["enabled"] = None
    assert baseline == multi_query
