from src.validators import finalize


def test_applicability_and_missing():
    outcome = finalize({"incident_type": "failed_transfer", "card_last4": "1234",
                        "phone": "123", "incident_date": "2026-12-06"}, "2026-12-05")
    assert outcome.fields.card_last4 is None
    assert outcome.status == "needs_clarification"
    assert outcome.missing == ["full_name", "cin", "phone", "incident_date", "amount_mad"]
    assert finalize({}, "2026-12-05", out_of_scope=True).missing == []
