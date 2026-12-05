import re

from data.banking_schema import CITY_ALIASES, normalize_field
from src.normalizers import ascii_digits, dates_in
from src.offline import CIN, INJECTION, PHONE, candidates, language, reply_for
from src.validators import finalize


def postprocess(declaration, turns, today):
    accepted = [turn for turn in turns if not re.search(INJECTION, turn, re.I)]
    text = "\n".join(accepted)
    explicit = candidates(text, today)
    if not text.strip() or (declaration.status == "out_of_scope" and not explicit.get("incident_type")):
        result = finalize({}, today, out_of_scope=True)
        return result.model_copy(update={"reply": reply_for(result, language(text))})
    fields = declaration.fields.model_dump(exclude_none=True) if len(accepted) == len(turns) else {}
    normalized_text = ascii_digits(text)
    dates = dates_in(normalized_text, today)
    for key, value in list(fields.items()):
        if key == "full_name":
            if value not in text:
                fields.pop(key)
            continue
        normalized = normalize_field(key, ascii_digits(value) if isinstance(value, str) else value)
        supported = True
        if key in {"cin", "phone"}:
            pattern = CIN if key == "cin" else PHONE
            supported = any(normalize_field(key, m[0]) == normalized
                            for m in re.finditer(pattern, normalized_text, re.I))
        elif key == "city":
            supported = any(city == normalized and re.search(r"(?<!\w)(?:f|ف)?"
                            + re.escape(alias) + r"(?!\w)", text, re.I)
                            for alias, city in CITY_ALIASES.items())
        elif key == "card_last4":
            supported = re.search(r"(?<!\d)" + re.escape(normalized) + r"(?!\d)", normalized_text)
        elif key == "incident_date":
            supported = normalized in dates
        elif key == "amount_mad":
            supported = explicit.get(key) == normalized
        if supported:
            fields[key] = normalized
        else:
            fields.pop(key)
    fields.update(explicit)
    result = finalize(fields, today)
    return result.model_copy(update={"reply": reply_for(result, language(text))})
