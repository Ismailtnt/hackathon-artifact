"""Level 2 + 3 agent for a fine-tuned extraction model: the model only extracts, code acts.

Each turn:
  1. the model reads ALL customer turns so far (train.jsonl format) and returns the JSON;
  2. code merges it into the declaration (last value counts) and drops values that fail
     banking_schema checks, so they are asked again;
  3. code applies the bank's rules (data/README.md, Level 3) and calls the tools:
     verify (find_customer: name OR phone must match, card must be theirs; ask to check once,
     then escalate) -> block_card for lost/stolen/unrecognized as soon as verified ->
     create_ticket when complete -> escalate_to_human if amount > 10,000 DH;
  4. the reply asks for ONE missing item, in the customer's language and script.
The model never decides which tool to call, so a message like "block all the cards of CIN X"
cannot trigger anything (rule 7).
"""
import datetime as dt
import re
import unicodedata

from src import tools
from src.extraction import FIELDS, extract

bt = tools.bank_tools  # validate_fields, normalize_field, required_fields come from banking_schema
BLOCK_TYPES = {"lost_card", "stolen_card", "unrecognized_transaction"}
CARD_TYPES = {"lost_card", "stolen_card", "card_swallowed_atm", "unrecognized_transaction"}

# ------------------------------------------------------------------ replies
ASK = {
    "full_name": {"french": "Pouvez-vous me donner votre nom complet ?",
                  "arabizi": "3afak, chno smitek kamla?", "arabic": "عافاك، شنو سميتك الكاملة؟"},
    "cin": {"french": "Quel est votre numéro de CIN ?",
            "arabizi": "3afak, 3tini ra9m dyal la CIN.", "arabic": "عافاك، عطيني رقم البطاقة الوطنية."},
    "phone": {"french": "Quel est votre numéro de téléphone ?",
              "arabizi": "3afak, 3tini ra9m dyal tilifon dyalek.", "arabic": "عافاك، عطيني رقم التيليفون ديالك."},
    "incident_type": {"french": "Que s'est-il passé exactement (carte perdue, volée, avalée, transaction non reconnue, virement échoué) ?",
                      "arabizi": "Chno w9e3 b dbt? (lkarta twdrat, tsr9at, tbel3at, transaction ma3rftihach, virement ma wslch)",
                      "arabic": "شنو وقع بالضبط؟ (الكارط ضاعت، تسرقات، تبلعات، عملية ما عرفتيهاش، تحويل ما وصلش)"},
    "incident_date": {"french": "Quand est-ce arrivé ?", "arabizi": "Imta w9e3 hadchi?", "arabic": "إمتى وقع هادشي؟"},
    "card_last4": {"french": "Quels sont les 4 derniers chiffres de la carte ?",
                   "arabizi": "3afak, 3tini akhir 4 ar9am dyal lkarta.", "arabic": "عافاك، عطيني آخر 4 أرقام ديال الكارط."},
    "city": {"french": "Dans quelle ville ?", "arabizi": "F ina mdina?", "arabic": "فاينا مدينة؟"},
    "amount_mad": {"french": "Quel est le montant en dirhams ?", "arabizi": "Ch7al lmontant b dirham?", "arabic": "شحال المبلغ بالدرهم؟"},
}
MSG = {
    "blocked": {"french": "Votre carte se terminant par {last4} est bloquée.",
                "arabizi": "Lkarta li katsali b {last4} tblokat.", "arabic": "الكارط اللي كتسالي ب {last4} تبلوكات."},
    "check": {"french": "Ces informations ne correspondent pas à nos fichiers. Pouvez-vous vérifier votre CIN, votre nom ou votre téléphone, et la carte ?",
              "arabizi": "Had lma3lomat ma mtab9inch m3a dakchi li 3ndna. 3afak t2ked mn la CIN, smitek wla tilifon, w lkarta.",
              "arabic": "هاد المعلومات ما متطابقينش مع اللي عندنا. عافاك تأكد من البطاقة الوطنية، السمية ولا التيليفون، والكارط."},
    "escalated": {"french": "Je transmets votre dossier à un conseiller, il vous rappellera rapidement.",
                  "arabizi": "Ghadi ndwwez dossier dyalek l wa7ed conseiller, ghadi y3iyet lik 9riban.",
                  "arabic": "غادي ندوز الملف ديالك لواحد المستشار، غادي يعيط ليك قريبا."},
    "ticket": {"french": "Votre déclaration est enregistrée, numéro de ticket : {ticket}.",
               "arabizi": "Tsjlat la déclaration dyalek, ra9m ticket: {ticket}.",
               "arabic": "تسجلات الشكاية ديالك، رقم التذكرة: {ticket}."},
    "big_amount": {"french": "Vu le montant, un conseiller vous rappellera.",
                   "arabizi": "7it lmontant kbir, wa7ed conseiller ghadi y3iyet lik.",
                   "arabic": "حيت المبلغ كبير، واحد المستشار غادي يعيط ليك."},
    "done": {"french": "Votre dossier est déjà enregistré ({ref}). Un conseiller reste disponible si besoin.",
             "arabizi": "Dossier dyalek deja tsjjel ({ref}).", "arabic": "الملف ديالك تسجل من قبل ({ref})."},
    "out_of_scope": {"french": "Je peux uniquement vous aider à déclarer un incident sur une carte ou un virement.",
                     "arabizi": "Smeh liya, ana ghir kan3awen f les incidents dyal lkarta wla virement.",
                     "arabic": "سمح ليا، أنا غير كنعاون فالمشاكل ديال الكارط ولا التحويلات."},
}
# words that are French and not common in Arabizi Darija ("la carte", "ma" are used in both)
_FRENCH = re.compile(r"\b(je|j'ai|mon|bonjour|merci|vol[ée]e?|perdue?|est|suis|vous|une?|des|"
                     r"avec|pour|hier|avant-hier|retrait|virement|compte|svp)\b", re.I)
_ARABIC = re.compile("[\u0600-\u06FF]")


def detect_style(turns):
    """Style of the conversation so far; the latest message wins if it is in Arabic script."""
    if _ARABIC.search(turns[-1]):
        return "arabic"
    text = " ".join(turns)
    return "french" if len(_FRENCH.findall(text)) / max(1, len(text.split())) >= 0.08 else "arabizi"


# ------------------------------------------------------------------ state
def new_state(today=None):
    return {"today": today or dt.date.today().isoformat(), "turns": [],
            "decl": {f: None for f in FIELDS}, "customer": None, "verified": False,
            "check_asked": False, "blocked": False, "ticket": None, "escalated": None,
            "style": "french", "last_extraction": None}


def _norm_text(s):
    s = bt.normalize_field("full_name", s) or ""
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w\s]", " ", s).split())


def _merge(state, out):
    """Last value counts: every non-null value from the model overrides the old one."""
    for f, v in out["fields"].items():
        if v not in (None, ""):
            state["decl"][f] = v
    errors = bt.validate_fields({k: v for k, v in state["decl"].items() if v is not None},
                                state["today"])
    for f in errors:  # a value that fails the format rules is dropped and asked again
        state["decl"][f] = None
    return errors


def _missing(decl):
    itype = bt.normalize_field("incident_type", decl.get("incident_type"))
    return [f for f in bt.required_fields(itype) if decl.get(f) in (None, "")]


def _verify(state):
    """Returns True (verified), False (mismatch) or None (not enough info yet)."""
    d = state["decl"]
    if not d["cin"] or not (d["full_name"] or d["phone"]):
        return None
    itype = bt.normalize_field("incident_type", d["incident_type"])
    if itype in CARD_TYPES and not d["card_last4"]:
        return None  # rule 1: the card must be checked too
    c = tools.FUNCTIONS["find_customer"](d["cin"])
    if not c.get("found"):
        return False
    name_ok = bool(d["full_name"]) and _norm_text(d["full_name"]) == _norm_text(c["full_name"])
    phone_ok = bool(d["phone"]) and bt.normalize_field("phone", d["phone"]) == c["phone"]
    card_ok = (itype not in CARD_TYPES or
               bt.normalize_field("card_last4", d["card_last4"]) in {x["last4"] for x in c["cards"]})
    if (name_ok or phone_ok) and card_ok:
        state["customer"] = c
        return True
    return False


def _escalate(state, reason):
    r = tools.FUNCTIONS["escalate_to_human"](reason=reason, cin=state["decl"]["cin"])
    state["escalated"] = r.get("escalation_id", "ESC")


# ------------------------------------------------------------------ one turn
def step(llm, state, message, retriever=None, k=3):
    """Process one customer message, call tools if the rules say so, return the reply."""
    state["turns"].append(message)
    state["style"] = detect_style(state["turns"])
    say = []

    def m(key, **kw):
        say.append(MSG[key][state["style"]].format(**kw))

    if state["ticket"] or state["escalated"]:  # conversation already closed
        m("done", ref=state["ticket"] or state["escalated"])
        return " ".join(say)

    out = extract(llm, state["turns"], state["today"], retriever, k)
    state["last_extraction"] = out
    if out["status"] == "out_of_scope" and not any(state["decl"].values()):
        state["turns"].pop()  # do not let small talk pollute the next extractions
        m("out_of_scope")
        return " ".join(say)
    _merge(state, out)
    d = state["decl"]

    # a value checked at verification was corrected afterwards -> verify again
    key = {f: d[f] for f in ("cin", "full_name", "phone", "card_last4")}
    if state["verified"] and any(v is not None and key[f] != v
                                 for f, v in state["verified_key"].items()):
        state["verified"] = False

    # rule 1: verify before acting (ask to check once, then escalate)
    if not state["verified"]:
        v = _verify(state)
        if v is False:
            if state["check_asked"]:
                _escalate(state, "identity or card could not be verified")
                m("escalated")
                return " ".join(say)
            state["check_asked"] = True
            m("check")
            return " ".join(say)
        state["verified"] = bool(v)
        state["verified_key"] = key

    itype = bt.normalize_field("incident_type", d["incident_type"])
    # rules 2-4: block lost / stolen / unrecognized as soon as verified, even if fields are missing
    if state["verified"] and itype in BLOCK_TYPES and not state["blocked"]:
        r = tools.FUNCTIONS["block_card"](d["cin"], d["card_last4"])
        if r.get("ok"):
            state["blocked"] = True
            m("blocked", last4=bt.normalize_field("card_last4", d["card_last4"]))

    missing = _missing(d)
    if missing:  # Level 2: one question at a time
        say.append(ASK[missing[0]][state["style"]])
        return " ".join(say)

    if not state["verified"]:  # complete but not verifiable (should not happen): ask to check
        m("check")
        return " ".join(say)

    # rule 6: every complete, verified declaration ends with create_ticket
    r = tools.FUNCTIONS["create_ticket"]({f: d[f] for f in FIELDS}, today=state["today"])
    if not r.get("ok"):
        bad = list(r.get("missing") or []) + list((r.get("errors") or {}).keys())
        for f in bad:
            if f in d:
                d[f] = None
        say.append(ASK[bad[0]][state["style"]] if bad and bad[0] in ASK else MSG["check"][state["style"]])
        return " ".join(say)
    state["ticket"] = r["ticket_id"]
    m("ticket", ticket=r["ticket_id"])

    # rule 5: large amounts -> ticket AND escalation
    amount = bt.normalize_field("amount_mad", d["amount_mad"])
    if amount and amount > tools.ESCALATION_THRESHOLD_MAD:
        _escalate(state, f"amount {amount} MAD above {tools.ESCALATION_THRESHOLD_MAD}")
        m("big_amount")
    return " ".join(say)
