import re

from data.banking_schema import FIELDS, norm_name, norm_phone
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


def missing_action_evidence(state):
    fields = state["fields"]
    evidence = {}
    expected = None
    for message in state.get("messages", []):
        if message["role"] == "assistant":
            expected = next((field for questions in QUESTIONS.values()
                             for field, question in zip(FIELDS, questions)
                             if message["content"].endswith(question)), None)
        elif not re.search(INJECTION, message["content"], re.I):
            evidence.update(candidates(message["content"], state["today"], expected))
            expected = None
    for key in ("incident_type", "cin"):
        if evidence.get(key) != fields.get(key):
            return key
    if fields.get("incident_type") in CARD_TYPES and evidence.get("card_last4") != fields.get("card_last4"):
        return "card_last4"
    if not any(fields.get(key) and evidence.get(key) == fields[key] for key in ("full_name", "phone")):
        return "phone"
    return None
