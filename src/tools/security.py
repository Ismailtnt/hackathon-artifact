import re

from data.banking_schema import norm_name, norm_phone
from src.offline import INJECTION, QUESTIONS, candidates

CARD_TYPES = {"lost_card", "stolen_card", "card_swallowed_atm", "unrecognized_transaction"}
BLOCK_TYPES = {"lost_card", "stolen_card", "unrecognized_transaction"}


def verified_identity(fields, customer):
    if not customer.get("found"):
        return False
    name_matches = bool(fields.get("full_name")) and (
        norm_name(fields["full_name"]) == norm_name(customer.get("full_name"))
    )
    phone_matches = bool(fields.get("phone")) and (
        norm_phone(fields["phone"]) == norm_phone(customer.get("phone"))
    )
    return name_matches or phone_matches


def supported_action(state):
    fields = state["fields"]
    evidence = {}
    expected_card = False
    for message in state.get("messages", []):
        if message["role"] == "assistant":
            expected_card = message["content"].endswith(tuple(questions[6] for questions in QUESTIONS.values()))
        elif not re.search(INJECTION, message["content"], re.I):
            evidence.update(candidates(message["content"], state["today"],
                                       "card_last4" if expected_card else None))
            expected_card = False
    return (evidence.get("incident_type") == fields.get("incident_type")
            and (fields.get("incident_type") not in CARD_TYPES
                 or evidence.get("card_last4") == fields.get("card_last4")))
