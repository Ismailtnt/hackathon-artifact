import re
import unicodedata
from datetime import date, timedelta

from data.banking_schema import normalize_field


DIGITS = {}
for digit, aliases in enumerate((
    "zero zéro sifr sefr صفر", "un une wa7d wahed wahd واحد", "deux jouj joj جوج زوج",
    "trois tlata talata ثلاثة تلاتة", "quatre reb3a rb3a arba3a ربعة أربعة",
    "cinq khamsa khmsa خمسة خمس", "six setta sitta ستة ست", "sept seb3a sb3a سبعة سبع",
    "huit tmenya tmnya thamaniya تمنية ثمانية", "neuf tes3a ts3a تسعة",
)):
    DIGITS.update(dict.fromkeys(aliases.split(), str(digit)))

WEEKDAYS = (
    "lundi tnin tnen ltnin التنين الاثنين الإثنين",
    "mardi tlat tleta tlatta الثلاثاء التلات",
    "mercredi larb3a larb3 الأربعاء الربعا",
    "jeudi lkhmis khmis الخميس",
    "vendredi jem3a jom3a ljm3a الجمعة",
    "samedi sebt sbet السبت",
    "dimanche l7ed l7d 7ed الحد الأحد",
)
MONTHS = ("janvier février mars avril mai juin juillet août septembre octobre novembre décembre").split()
HUNDREDS = {
    "mia": 100, "mya": 100, "مية": 100, "miya": 100, "mitin": 200, "mitayn": 200,
    "ميتين": 200, "مئتين": 200, "tlatmya": 300, "تلاتمية": 300, "ثلاثمية": 300,
    "rb3mya": 400, "reb3mya": 400, "ربعمية": 400, "khamsmya": 500, "خمسمية": 500,
    "setmya": 600, "settmya": 600, "ستمية": 600, "seb3mya": 700, "سبعمية": 700,
    "tmenmya": 800, "تمنمية": 800, "tes3mya": 900, "تسعمية": 900,
}


def ascii_digits(text):
    return "".join(str(unicodedata.decimal(char)) if char.isdecimal() else char for char in text)


def spoken_phone(text):
    tokens = text.casefold().split()
    if len(tokens) == 10 and all(token in DIGITS for token in tokens):
        return "".join(DIGITS[token] for token in tokens)
    return None


def amount(text):
    value = ascii_digits(text).strip().casefold()
    if re.fullmatch(r"\d{1,3}(?:[ .\u202f\u00a0]\d{3})+(?:,\d{1,2})?", value):
        value = re.sub(r"[ .\u202f\u00a0]", "", value)
    if re.fullmatch(r"\d+(?:[.,]\d{1,2})?", value):
        return normalize_field("amount_mad", value)
    tokens = value.split()
    if not tokens:
        return None
    total = 0
    group = 0
    used = False
    for token in tokens:
        if token in {"w", "و", "et"}:
            continue
        used = True
        if token in DIGITS:
            group += int(DIGITS[token])
        elif token in HUNDREDS:
            group += HUNDREDS[token]
        elif token in {"cent", "cents"}:
            group = (group or 1) * 100
        elif token in {"alf", "alaf", "آلاف", "الاف", "ألف", "الف", "mille"}:
            total += (group or 1) * 1000
            group = 0
        elif token in {"alfin", "alfayn", "ألفين", "الفين"}:
            total += 2000
        else:
            return None
    return float(total + group) if used else None


def dates_in(text, today):
    now = date.fromisoformat(today)
    text = ascii_digits(text.casefold())
    accentless = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    weekday_aliases = {alias: i for i, names in enumerate(WEEKDAYS) for alias in names.split()}
    candidates = []

    def add(match, value):
        if (now - value).days in range(366):
            candidates.append((match.start(), value.isoformat()))

    for regex, days in (
        (r"\b(?:avant-hier|9bel lbare7|أول أمس)\b", 2),
        (r"(?<![\w-])(?:hier|lbare7|lbar7|البارح|البارحة)\b", 1),
        (r"\b(?:aujourd'hui|ce matin|lyoum|llyoum|اليوم|هاد الصباح)\b", 0),
    ):
        for match in re.finditer(regex, text):
            add(match, now - timedelta(days=days))
    for match in re.finditer(r"\b(?:il y a|9bel|qbel|قبل)\s+(\d{1,3})\s*(?:jours?|iyam|iyyam|أيام|ايام)\b", text):
        add(match, now - timedelta(days=int(match[1])))
    for match in re.finditer(r"\b(?:" + "|".join(weekday_aliases) + r")\b", text):
        weekday = weekday_aliases[match[0]]
        add(match, now - timedelta(days=(now.weekday() - weekday) % 7 or 7))
    bare_months = ["".join(c for c in unicodedata.normalize("NFD", m) if not unicodedata.combining(c))
                   for m in MONTHS]
    month_number = {name: i + 1 for i, name in enumerate(bare_months)}
    for regex, kind in (
        (r"\b(\d{4})-(\d{2})-(\d{2})\b", "iso"),
        (r"(?<![\d/])(\d{1,2})/(\d{1,2})(?:/(\d{4}))?(?![\d/])", "slash"),
        (r"\b(\d{1,2})\s+(" + "|".join(bare_months) + r")(?:\s+(\d{4}))?\b", "month"),
    ):
        for match in re.finditer(regex, accentless):
            try:
                if kind == "iso":
                    value = date.fromisoformat(match[0])
                else:
                    month = int(match[2]) if kind == "slash" else month_number[match[2]]
                    value = date(int(match[3]) if match[3] else now.year, month, int(match[1]))
                    if not match[3] and value > now:
                        value = value.replace(year=now.year - 1)
                add(match, value)
            except ValueError:
                continue
    return [value for _, value in sorted(candidates)]
