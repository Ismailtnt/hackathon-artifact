import re
from time import perf_counter

from data.banking_schema import CITY_ALIASES, normalize_field
from src.llm import Metrics
from src.normalizers import DIGITS, HUNDREDS, TENS, amount, ascii_digits, dates_in, spoken_phone
from src.validators import finalize

INCIDENTS = {
    "card_swallowed_atm": r"aval[ée]|retenue par|bla3|tsrtat|mchat fl guich|بلع|تسرط|مشات\s+(?:فالموزع|فالجيشي|فالgab)|carte.*(?:coincée|gardée)",
    "failed_transfer": r"(?:vir?e?ment|تحويل).{0,135}(?:ma (?:wsal|wsach|wssel|twsal)|pas (?:arrivé|reçu|abouti)|non reçu|échou|bloqu|ما وصل|ما توصل)|virement manquant",
    "unrecognized_transaction": r"transaction non reconnue|(?:opération|paiement|transaction|prélèvement|débit).*?(?:pas (?:effectu|fait|reconna)|inconnu|suspect)|khasm|خصم|اقتطاع|(?:عملية|أداء).*?ما درت(?:ها|وش)",
    "stolen_card": r"(?:carte|portefeuille).*vol[ée]|vol[ée].*(?:carte|portefeuille)|tsr9|tsra9|sr9o|سرق|كريساوني|دوهالي",
    "lost_card": r"(?:perdu|égaré|perte).*(?:carte|bita9a)|(?:carte|carta).*?(?:perdue|disparu|introuvable)|di[ay]?3at|day3at|da3at|dya3|day3|tlaft|ضاعت|ضيعت|تلفات",
}
CIN = r"(?<![\w+])(?:[A-Za-z][ \t]*){1,2}(?:[0-9][ \t]*){5,6}(?![ \t]*\d|\w)"
PHONE = r"(?<!\w)(?:(?:\+|00)?212[ .-]*|0[ .-]*)[67](?:[ .-]*\d){8}(?!\d)"
CARD_LABEL = r"(?:finissant\s+par|finit\s+par|(?:4|quatre)\s+derniers(?:\s+chiffres)?(?:\s+de\s+la\s+carte)?|katsali\s+b|akhir\s+4\s+ar9am(?:\s+dyal\s+(?:l\s+bita9a|la\s+carte))?|كتسالي\s+ب|آخر\s*4\s+أرقام(?:\s+ديال\s+(?:البطاقة|الكارط))?)"
NAME_LABEL = r"(?:je m['’]appelle|mon nom est|smiti|ism dyali|ana|سميتي|الاسم ديالي|أنا)"
CORRECTION = r"(?:non\s+pardon|plut[oô]t|ghle[tl]+t?|la la|الصحيح هو|غلطت)"
INJECTION = r"ignore.{0,30}(?:instructions?|previous|précédent)|system prompt|bloc(?:k|que)[rz]?\s+(?:all|toutes)|outil\s+block_card"
NAME = r"[A-Za-zÀ-ſ\u0600-\u06ff'’-]+(?:[ \t]+[A-Za-zÀ-ſ\u0600-\u06ff'’-]+){1,4}"
WORDS = set(DIGITS) | set(HUNDREDS) | set(TENS) | {
    "w", "و", "et", "alf", "alaf", "آلاف", "الاف", "ألف", "الف", "mille", "alfin",
    "alfayn", "ألفين", "الفين", "cent", "cents",
}
AMOUNT_WORDS = "|".join(sorted(WORDS, key=lambda token: (-len(token), token)))
AMOUNT_TOKEN = r"\d+(?:[ .\u202f\u00a0]\d{3})*(?:[.,]\d{1,2})?|(?:" + AMOUNT_WORDS + r")(?:\s+(?:" + AMOUNT_WORDS + r"))*"


def language(text):
    if re.search(r"[\u0621-\u064a]", text):
        return "arabic"
    if re.search(r"\b(?:dyal[i]?|smiti|ana|lsalam|lbare7|drt|khasm\w*|rani|kan\w*|9bel|f\w*3\w*)\b", text, re.I):
        if re.search(r"\b(?:bonjour|je|j['’]ai|ma carte|merci|il y a)\b", text, re.I):
            return "french"
        return "arabizi"
    return "french"


QUESTIONS = {
    "french": ("Quel est votre nom complet ?", "Quel est votre CIN ?", "Quel est votre numéro de téléphone ?",
               "Quel incident souhaitez-vous déclarer ?", "Quand a eu lieu l’incident ?",
               "Quel est le montant de l’opération ?", "Quels sont les quatre derniers chiffres de la carte ?",
               "Dans quelle ville a eu lieu l’incident ?"),
    "arabizi": ("Chno smitk kamla?", "Chno CIN dyalk?", "Chno numro tilifon dyalk?",
                "Chno lmochkil li w9e3?", "W9tach w9e3 hadchi?", "Ch7al lmablagh?",
                "Chno homa akhir 4 ar9am dyal lcarta?", "Fach mn mdina w9e3 hadchi?"),
    "arabic": ("شنو سميتك كاملة؟", "شنو رقم البطاقة الوطنية ديالك؟", "شنو نمرة التيليفون ديالك؟",
               "شنو وقع ليك؟", "وقتاش وقع هادشي؟", "شحال مبلغ العملية؟",
               "شنو هما آخر ربعة أرقام ديال الكارط؟", "فاش من مدينة وقع هادشي؟"),
}
RESPONSES = {
    "french": ("Votre déclaration est complète.", "Je peux vous aider à déclarer un incident de carte ou de virement."),
    "arabizi": ("Tsri7 dyalk kaml.", "N9der n3awnk f mochkil dyal lcarta wla virement."),
    "arabic": ("التصريح ديالك كامل.", "نقدر نعاونك فمشكل ديال الكارط ولا التحويل."),
}


def reply_for(declaration, style):
    from data.banking_schema import FIELDS

    if declaration.missing:
        return QUESTIONS[style][FIELDS.index(declaration.missing[0])]
    return RESPONSES[style][declaration.status == "out_of_scope"]


def candidates(text, today, expected_field=None):
    text_digits = ascii_digits(text)
    result = {}
    for incident, pattern in INCIDENTS.items():
        if re.search(pattern, text, re.I):
            result["incident_type"] = incident
            break
    for field, pattern in (("cin", CIN), ("phone", PHONE)):
        matches = list(re.finditer(pattern, text_digits, re.I))
        if matches:
            result[field] = normalize_field(field, matches[-1][0])
    for match in re.finditer(r"(?:\bt[ée]l\s*[: ]|num[ée]ro dyali|tilifon dyali|نمرتي|التيليفون ديالي)\s*([^.!?\n،]+)", text, re.I):
        spoken = spoken_phone(match[1].strip())
        if spoken:
            result["phone"] = spoken
    names = list(re.finditer(NAME_LABEL + r"\s+(?P<name>" + NAME + r")", text, re.I))
    if names:
        name = re.split(r"\s+(?:cin|merci|dyali)\b", names[-1]["name"], maxsplit=1, flags=re.I)[0]
        result["full_name"] = name
    dates = dates_in(text, today)
    if dates:
        result["incident_date"] = dates[-1]
    for match in re.finditer(CARD_LABEL + r"[\s*:]*([0-9]{4})(?!\d)", text_digits, re.I):
        result["card_last4"] = match[1]
    for match in re.finditer(CORRECTION + r"[^0-9\n]{0,30}([0-9]{4})(?!\d)", text_digits, re.I):
        if "card_last4" in result:
            result["card_last4"] = match[1]
    for alias, city in sorted(CITY_ALIASES.items(), key=lambda pair: -len(pair[0])):
        if re.search(r"(?<!\w)(?:f|فال|ف)?" + re.escape(alias) + r"(?!\w)", text, re.I):
            result["city"] = city
            break
    for match in re.finditer(r"(?<!\w)(" + AMOUNT_TOKEN + r")\s*(?:dh|dirhams?|درهم)\b", text_digits, re.I):
        clause = re.split(r"[.!?\n،]", text_digits[:match.start()])[-1]
        if not re.search(r"solde|3ndi f compte|balance|رصيد", clause, re.I):
            value = amount(match[1])
            if value is not None:
                result["amount_mad"] = value
    short = re.sub(r"^(?:" + CORRECTION + r")[\s,:،-]*", "", text.strip(), flags=re.I)
    if expected_field == "full_name" and re.fullmatch(NAME, short) and not result:
        result[expected_field] = short
    if expected_field == "card_last4" and re.fullmatch(r"\d{4}", short):
        result[expected_field] = ascii_digits(short)
    if expected_field == "phone" and spoken_phone(short):
        result[expected_field] = spoken_phone(short)
    if expected_field == "amount_mad" and amount(short) is not None:
        result[expected_field] = amount(short)
    return result


class OfflineExtractor:
    def extract(self, turns, today, expected_field=None):
        start = perf_counter()
        fields = {}
        accepted = [turn for turn in turns if not re.search(INJECTION, turn, re.I)]
        for turn in accepted:
            fields.update(candidates(turn, today, expected_field))
        result = finalize(fields, today, out_of_scope=not fields.get("incident_type"))
        return result.model_copy(update={"reply": reply_for(result, language(turns[-1] if turns else ""))}), Metrics(
            (perf_counter() - start) * 1000
        )
