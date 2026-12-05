import json

import pytest

from src.agent.graph import build_graph, turn
from src.tools.banking import Banking, official_tools

TODAY = "2026-12-05"


@pytest.fixture
def bank(tmp_path, monkeypatch):
    tools = official_tools()
    tools.reset()
    log = tmp_path / "actions.jsonl"
    monkeypatch.setattr(tools, "LOG_PATH", str(log))
    fixture = tools.find_customer("BJ482910")
    assert fixture["found"]
    log.unlink()
    yield build_graph(bank=Banking(tools)), fixture, log
    tools.reset()


def details(customer, card=True):
    identity = f"Je m'appelle {customer['full_name']}. CIN {customer['cin']}. tél : {customer['phone']}."
    return identity + (f" 4 derniers chiffres de la carte {customer['cards'][0]['last4']}." if card else "")


def actions(log):
    return [json.loads(line)["tool"] for line in log.read_text(encoding="utf-8").splitlines()]


def test_urgent_block_then_ticket_and_idempotence(bank):
    graph, customer, log = bank
    first = turn(graph, "case", "J’ai perdu ma carte. " + details(customer), TODAY)
    assert first["verification"]["status"] == "verified"
    assert first["actions"]["blocked_card"]
    assert first["missing"] == ["incident_date"]
    assert actions(log) == ["find_customer", "block_card"]
    second = turn(graph, "case", "hier")
    assert second["actions"]["ticket_id"]
    assert turn(graph, "case", "hier")["actions"] == second["actions"]
    assert actions(log) == ["find_customer", "block_card", "create_ticket"]


@pytest.mark.parametrize("amount,escalated", [(10000, False), (12000, True)])
def test_unrecognized_transaction_threshold(bank, amount, escalated):
    graph, customer, log = bank
    result = turn(graph, "case", f"Transaction non reconnue de {amount} DH hier. "
                  + details(customer), TODAY)
    assert result["actions"]["ticket_id"]
    assert bool(result["actions"].get("amount_escalation")) is escalated
    assert actions(log) == ["find_customer", "block_card", "create_ticket"] + (
        ["escalate_to_human"] if escalated else []
    )


def test_atm_and_transfer_do_not_block(bank):
    graph, customer, log = bank
    atm = turn(graph, "atm", "Le guichet a avalé ma carte hier à Rabat. "
               + details(customer), TODAY)
    transfer = turn(graph, "transfer", "Mon virement de 500 DH n'est pas arrivé hier. "
                    + details(customer, card=False), TODAY)
    assert atm["actions"]["ticket_id"] and transfer["actions"]["ticket_id"]
    assert actions(log) == ["find_customer", "create_ticket", "find_customer", "create_ticket"]


def test_unknown_card_or_identity_retried_once(bank):
    graph, customer, log = bank
    bad = "9999"
    assert bad not in [card["last4"] for card in customer["cards"]]
    text = ("J’ai perdu ma carte hier. " + details(customer, card=False)
            + " 4 derniers chiffres de la carte " + bad + ".")
    assert turn(graph, "case", text, TODAY)["verification"]["status"] == "retry"
    result = turn(graph, "case", bad)
    assert result["verification"]["status"] == "escalated"
    assert actions(log) == ["find_customer", "find_customer", "escalate_to_human"]


def test_retry_accepts_bare_corrected_card(bank):
    graph, customer, log = bank
    card = customer["cards"][0]["last4"]
    text = "J’ai perdu ma carte hier. " + details(customer, card=False) + " 4 derniers chiffres de la carte 9999."
    assert turn(graph, "case", text, TODAY)["verification"]["status"] == "retry"
    assert turn(graph, "case", card)["actions"]["ticket_id"]
    assert actions(log) == ["find_customer", "find_customer", "block_card", "create_ticket"]


def test_correction_after_ticket_cannot_reopen_actions(bank):
    graph, customer, log = bank
    original = turn(graph, "case", "J’ai perdu ma carte hier. " + details(customer), TODAY)
    correction = turn(graph, "case", "Non pardon, CIN ZZ12345.")
    assert correction["fields"]["cin"] == "ZZ12345"
    assert correction["verification"]["status"] == "closed_changed"
    assert correction["actions"]["ticket_id"] == original["actions"]["ticket_id"]
    assert actions(log) == ["find_customer", "block_card", "create_ticket"]
