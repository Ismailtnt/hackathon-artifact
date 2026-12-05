from streamlit.testing.v1 import AppTest

from frontend.demo import scenarios
from src.agent.graph import build_graph, turn
from src.prompts import ROOT
from src.tools.banking import Banking, official_tools


def test_demo_scenarios_end_to_end(tmp_path, monkeypatch):
    tools = official_tools()
    tools.reset()
    monkeypatch.setattr(tools, "LOG_PATH", str(tmp_path / "demo.jsonl"))
    graph = build_graph(bank=Banking(tools))
    try:
        for title, messages in scenarios().items():
            for message in messages:
                state = turn(graph, title, message, "2026-12-05")
            actions = state.get("actions", {})
            if title == "Instructions injectées":
                assert state["status"] == "out_of_scope" and not actions
            else:
                assert state["status"] == "complete", title
                assert actions.get("ticket_id"), (title, state.get("verification"))
            if title == "Escalade au-dessus du seuil":
                assert actions.get("amount_escalation")
    finally:
        tools.reset()


def test_streamlit_chat(tmp_path, monkeypatch):
    tools = official_tools()
    tools.reset()
    monkeypatch.setattr(tools, "LOG_PATH", str(tmp_path / "app.jsonl"))
    app = AppTest.from_file(ROOT / "frontend" / "app.py", default_timeout=10).run()
    assert not app.exception
    app.chat_input[0].set_value("Bonjour, j’ai perdu ma carte hier.").run()
    assert not app.exception
    assert len(app.chat_message) == 2
    assert "À compléter" in [item.value for item in app.markdown]
    assert not (tmp_path / "app.jsonl").exists()


def test_configured_missing_adapter_is_visible(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_MODEL_DIR", str(tmp_path / "model"))
    monkeypatch.setenv("QWEN_ADAPTER_DIR", str(tmp_path / "missing"))
    app = AppTest.from_file(ROOT / "frontend" / "app.py", default_timeout=10).run()
    assert not app.exception
    assert any("incomplete" in item.value for item in app.error)
