import importlib
import sys
from threading import RLock

from src.offline import QUESTIONS
from src.prompts import ROOT
from src.tools.security import BLOCK_TYPES, CARD_TYPES, missing_action_evidence, verified_identity
from src.validators import finalize
from data.banking_schema import FIELDS

_BANK_LOCK = RLock()
REPLIES = {
    "french": {
        "retry": "La vérification a échoué. Pouvez-vous vérifier cette information ? ",
        "blocked": "La carte a été bloquée.",
        "ticket": "Votre ticket est {ticket}.",
        "callback": "Un conseiller vous rappellera.",
        "uncertain": "La banque n’a pas confirmé l’action. Contactez un conseiller.",
        "closed_changed": "Le ticket {ticket} est déjà ouvert. Contactez un conseiller pour le corriger.",
    },
    "arabizi": {
        "retry": "Ma t2kkednach mn had lma3louma. 3afak t2kked. ",
        "blocked": "Lcarta tblockat.",
        "ticket": "Numro ticket dyalk howa {ticket}.",
        "callback": "Wa7d lmostachar ghadi y3ayet lik.",
        "uncertain": "Lbanka ma akkdatsh l3amaliya. Ttassel b mostachar.",
        "closed_changed": "Ticket {ticket} rah m7elloul. Ttassel b mostachar bach tsse77o.",
    },
    "arabic": {
        "retry": "ما تأكدناش من هاد المعلومة. عافاك تأكد. ",
        "blocked": "الكارط تبلوكات.",
        "ticket": "رقم التذكرة ديالك هو {ticket}.",
        "callback": "غادي يعيط ليك مستشار.",
        "uncertain": "البنك ما أكدش العملية. تاصل بمستشار.",
        "closed_changed": "التذكرة {ticket} تسجلات. تاصل بمستشار باش تصححها.",
    },
}


def official_tools():
    # The official back office imports banking_schema as a top-level module.
    folder = str(ROOT / "data")
    sys.path.insert(0, folder)
    try:
        return importlib.import_module("bank_tools")
    finally:
        sys.path.pop(0)


class Banking:
    def __init__(self, tools=None):
        self.tools = tools if tools is not None else official_tools()

    def __call__(self, state):
        verification = dict(state.get("verification", {}))
        actions = dict(state.get("actions", {}))
        messages = REPLIES[state["style"]]
        with _BANK_LOCK:
            try:
                reply = self.process(state, verification, actions, messages)
            except OSError:
                # The official tool might have mutated memory before a log write failed.
                # Freeze the conversation instead of attempting the action again.
                actions["uncertain"] = True
                reply = messages["uncertain"]
        return {"verification": verification, "actions": actions, "reply": reply,
                "stages": [*state["stages"], "bank_policy"]}

    def process(self, state, verification, actions, messages):
        fields = state["fields"]
        cin = fields["cin"]
        card = fields["card_last4"]
        incident = fields["incident_type"]
        if actions.get("uncertain"):
            return messages["uncertain"]
        if actions.get("verification_escalation"):
            return messages["callback"]
        if actions.get("ticket_id"):
            if verification.get("ticket_fields") != fields:
                verification["status"] = "closed_changed"
                return messages["closed_changed"].format(ticket=actions["ticket_id"])
            verification["status"] = "verified"
            return self.summary(actions, messages)
        declaration = finalize(fields, state["today"])
        if declaration.fields.model_dump() != fields:
            return messages["uncertain"]
        if not cin or not (fields["full_name"] or fields["phone"]) or (incident in CARD_TYPES and not card):
            verification["status"] = "pending"
            return ""
        unsupported = missing_action_evidence(state)
        if unsupported:
            verification.update(status="pending", field=unsupported)
            return QUESTIONS[state["style"]][FIELDS.index(unsupported)]

        fingerprint = (cin, fields["full_name"], fields["phone"], card if incident in CARD_TYPES else None)
        if verification.get("status") != "verified" or tuple(verification.get("fingerprint", ())) != fingerprint:
            customer = self.tools.find_customer(cin)
            failed_field = None
            if not verified_identity(fields, customer):
                failed_field = "phone" if customer.get("found") else "cin"
            elif incident in CARD_TYPES and not any(entry["last4"] == card for entry in customer.get("cards", [])):
                failed_field = "card_last4"
            if failed_field:
                failures = verification.get("failures", 0) + 1
                verification.update(status="retry", failures=failures, field=failed_field)
                if failures == 1:
                    return messages["retry"] + QUESTIONS[state["style"]][FIELDS.index(failed_field)]
                result = self.tools.escalate_to_human("identity or card verification failed", cin)
                if result.get("ok") is not True:
                    actions["uncertain"] = True
                    return messages["uncertain"]
                actions["verification_escalation"] = result["escalation_id"]
                verification["status"] = "escalated"
                return messages["callback"]
            verification.update(status="verified", fingerprint=fingerprint, field=None)

        target = (cin, card)
        if actions.get("blocked_card") and tuple(actions["blocked_card"]) != target:
            result = self.tools.escalate_to_human("incident corrected after a card was blocked", cin)
            if result.get("ok") is not True:
                actions["uncertain"] = True
                return messages["uncertain"]
            actions["verification_escalation"] = result["escalation_id"]
            verification["status"] = "escalated"
            return messages["callback"]

        if incident in BLOCK_TYPES and not actions.get("blocked_card"):
            result = self.tools.block_card(cin, card)
            if result.get("ok") is not True:
                actions["uncertain"] = True
                return messages["uncertain"]
            actions["blocked_card"] = target
        if declaration.status == "complete":
            result = self.tools.create_ticket(fields, today=state["today"])
            if result.get("ok") is not True:
                actions["uncertain"] = True
                return messages["uncertain"]
            actions["ticket_id"] = result["ticket_id"]
            verification["ticket_fields"] = dict(fields)
            if (fields["amount_mad"] or 0) > self.tools.ESCALATION_THRESHOLD_MAD:
                result = self.tools.escalate_to_human("amount above threshold", cin)
                if result.get("ok") is not True:
                    actions["uncertain"] = True
                    return self.summary(actions, messages) + " " + messages["uncertain"]
                actions["amount_escalation"] = result["escalation_id"]
        if actions.get("blocked_card") and declaration.missing:
            question = QUESTIONS[state["style"]][FIELDS.index(declaration.missing[0])]
            return messages["blocked"] + " " + question
        return self.summary(actions, messages)

    @staticmethod
    def summary(actions, messages):
        parts = []
        if actions.get("blocked_card"):
            parts.append(messages["blocked"])
        if actions.get("ticket_id"):
            parts.append(messages["ticket"].format(ticket=actions["ticket_id"]))
        if actions.get("amount_escalation"):
            parts.append(messages["callback"])
        return " ".join(parts)
