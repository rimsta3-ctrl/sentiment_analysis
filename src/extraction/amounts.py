"""Find amounts and currencies in text. Shared by the grounding validator and the regex baseline."""
import re

CURRENCY_PATTERNS = {
    "EUR": r"€|\beuros?\b|\beur\b",
    "USD": r"\$|\bdollars?\b|\busd\b|\bbucks\b",
    "GBP": r"£|\bpounds?\b|\bgbp\b|\bquid\b",
    "CHF": r"\bchf\b|\b(?:swiss )?francs?\b",
}
_ANY_CURRENCY = "|".join(CURRENCY_PATTERNS.values())
_DIGITS = r"\d{1,3}(?:[ ,.]\d{3})+(?:[.,]\d{1,2})?(?!\d)|\d+(?:[.,]\d{1,2})?(?!\d)"
_AMOUNT = re.compile(rf"(?P<num>{_DIGITS})\s?(?P<k>k\b)?", re.I)

_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_TENS = {w: (i + 2) * 10 for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_WORD = "|".join([*_UNITS, *_TENS, "hundred", "thousand"])
_WORDS = re.compile(rf"\b(?:(?:a|an)\s+)?(?:{_WORD})(?:[\s-]+(?:and\s+)?(?:{_WORD}))*\b", re.I)


def parse_number(raw: str) -> float:
    """'1,000' '1.000' '1 000' -> 1000; '12.50' '12,50' -> 12.5; '1,250.75' -> 1250.75"""
    raw = raw.replace(" ", "")
    decimals = re.search(r"[.,](\d{1,2})$", raw)
    whole = raw[: decimals.start()] if decimals else raw
    return float(re.sub(r"[.,]", "", whole) + ("." + decimals.group(1) if decimals else ""))


def _parse_words(phrase: str) -> float:
    total = current = 0
    for w in re.findall(r"[a-z]+", phrase.lower()):
        if w in _UNITS:
            current += _UNITS[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w == "hundred":
            current = max(current, 1) * 100
        elif w == "thousand":
            total, current = total + max(current, 1) * 1000, 0
    return float(total + current)


def find_numbers(text: str) -> list[tuple[int, int, float]]:
    """(start, end, value) of every number in the text, digits or English words."""
    found = [(m.start(), m.end(), parse_number(m["num"]) * (1000 if m["k"] else 1)) for m in _AMOUNT.finditer(text)]
    found += [(m.start(), m.end(), _parse_words(m[0])) for m in _WORDS.finditer(text)]
    return sorted(found)


def find_money(text: str) -> list[tuple[int, int, float]]:
    """Only the numbers with a currency directly before or after them."""
    return [(s, e, v) for s, e, v in find_numbers(text)
            if re.match(rf"\s?-?(?:{_ANY_CURRENCY})", text[e:], re.I)
            or re.search(rf"(?:{_ANY_CURRENCY})\s?$", text[:s], re.I)]


def find_currencies(text: str) -> set[str]:
    return {code for code, pattern in CURRENCY_PATTERNS.items() if re.search(pattern, text, re.I)}
