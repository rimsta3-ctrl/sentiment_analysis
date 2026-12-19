"""Classic baselines: keyword/regex rules for every field, and TF-IDF + logistic regression for the category."""
import re

from .amounts import find_currencies, find_money, find_numbers
from .schemas import ReviewExtraction, RuleExtraction

_CATEGORY = {
    "meals": r"\bmeals?\b|\blunch|\bdinners?\b|\bbreakfast|\brestaurants?\b|\bfood\b",
    "lodging": r"\bhotels?\b|\blodging\b|\brooms?\b|\baccommodation\b",
    "flights": r"\bflights?\b|\bplane\b|\bairfare\b|\bairline\b",
    "ground_transport": r"\btaxis?\b|\btrains?\b|\bcar\b|\bcabs?\b|\bbus\b",
    "software": r"\bsoftware\b|\blicen[cs]es?\b|\bsubscriptions?\b",
    "office_supplies": r"\boffice suppl|\bstationery\b|\bsupplies\b",
    "training": r"\btrainings?\b|\bcourses?\b|\bconferences?\b",
    "entertainment": r"\bentertainment\b|\bclient events?\b",
    "any": r"\b(?:any|all|every) (?:expenses?|purchases?)\b",
}
_CONDITION = [  # first match wins
    ("at_least", r"\bor more\b|\bat least\b|\bfrom\b|\bstarting at\b|\bat or above\b|\bupwards\b"),
    ("up_to", r"\bup to\b|\bat most\b|\bmaximum\b"),
    ("under", r"\bunder\b|\bbelow\b|\bless than\b"),
    ("over", r"\bover\b|\babove\b|\bmore than\b|\bexceed"),
]
_NO_APPROVAL = r"\b(?:no|not|without|never)\b.*\b(?:approval|approved|sign-?off)\b|\bauto(?:matic(?:ally)?|-approved)?\b"
_APPROVAL = r"\bapprov|\bsign(?:ed)?[ -]?off\b|\bpermission\b|\bauthori[sz]"


def _first(patterns, text):
    items = patterns.items() if isinstance(patterns, dict) else patterns
    return next((name for name, p in items if re.search(p, text, re.I)), None)


def regex_category(text: str) -> str | None:
    return _first(_CATEGORY, text)


def regex_rules(text: str) -> RuleExtraction:
    rules, category = [], None
    for clause in re.split(r";|\.\s|, (?:and|while|but)\b", text):
        category = regex_category(clause) or category  # "..., and above 200 euros": same category
        if category is None or not re.search(_APPROVAL, clause, re.I):
            continue
        amounts = find_money(clause) or find_numbers(clause)
        threshold = amounts[0][2] if amounts else None
        currency = next(iter(sorted(find_currencies(clause))), None) if amounts else None
        approver = "auto" if re.search(_NO_APPROVAL, clause, re.I) else _first(
            {a: rf"\b{a}" for a in ("manager", "finance", "director")}, clause)
        rules.append({"category": category, "condition": (_first(_CONDITION, clause) or "over") if amounts else "always",
                      "threshold": threshold, "currency": currency, "approver": approver})
    return RuleExtraction.model_validate({"rules": rules})


_ASPECT = {
    "food": r"\bfood\b|\bmeal|\bdish|\bpizza|\bpasta\b|\bdessert|\bsoup\b",
    "service": r"\bservice\b|\bstaff\b|\bwait(?:er|ress|ed|ing)",
    "price": r"\bpric|\bexpensive\b|\bcheap\b|\bvalue\b|\bcost",
    "ambience": r"\batmosphere\b|\bambien|\bdecor\b|\bnois",
    "cleanliness": r"\bclean|\bdirty\b|\bfilthy\b|\bspotless\b",
    "location": r"\blocation\b|\barea\b|\bneighbou?rhood\b",
    "acting": r"\bacting\b|\bactors?\b|\bactress|\bperformance",
    "plot": r"\bplot\b|\bstory\b|\bscript\b|\bending\b",
    "directing": r"\bdirect(?:ing|or|ion)\b",
    "visuals": r"\bvisuals?\b|\bcinematography\b|\beffects\b",
    "music": r"\bmusic\b|\bsoundtrack\b|\bscore\b",
    "pacing": r"\bpac(?:e|ing)\b|\blong\b|\bslow\b|\bdragged\b",
}
_POSITIVE = (r"\b(?:good|great|excellent|amazing|wonderful|brilliant|superb|lovely|beautiful|delicious|friendly|perfect|"
             r"stunning|fantastic|love[ds]?|best|better|kind|spotless|gripping|clever|pretty|cheap)\b")
_NEGATIVE = (r"\b(?:bad|terrible|awful|dirty|filthy|slow|boring|predictable|wooden|bland|expensive|annoying|weak|worst|"
             r"rude|cold|poor|waste|outrageous|shame|unsafe|dragged|nightmare|noisy?|long)\b")
_NEGATION = r"\b(?:not|never|no|nothing|cannot)\b|n't\b"


def _polarity(clause: str) -> str:
    score = len(re.findall(_POSITIVE, clause, re.I)) - len(re.findall(_NEGATIVE, clause, re.I))
    if re.search(_NEGATION, clause, re.I):
        score = -score
    return "positive" if score > 0 else "negative" if score < 0 else "neutral"


def regex_review(text: str) -> ReviewExtraction:
    aspects, polarities = {}, set()
    for clause in re.split(r"[.;,]|\bbut\b|\byet\b|\balthough\b|\bwhile\b|\band\b", text):
        polarity = _polarity(clause)
        polarities.add(polarity)
        for aspect, pattern in _ASPECT.items():
            if re.search(pattern, clause, re.I):
                aspects.setdefault(aspect, polarity)
    polarities.discard("neutral")
    overall = "mixed" if len(polarities) == 2 else polarities.pop() if polarities else "neutral"
    return ReviewExtraction.model_validate(
        {"overall": overall, "aspects": [{"aspect": a, "sentiment": s} for a, s in aspects.items()]})


REGEX_BASELINES = {"rule": regex_rules, "review": regex_review}


def tfidf_category_predictions(texts: list[str], categories: list[str]) -> list[str]:
    """Same model family as src/baseline_model.py, scored leave-one-out because there is so little data."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneOut, cross_val_predict
    from sklearn.pipeline import make_pipeline

    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                          LogisticRegression(max_iter=2000, C=10, class_weight="balanced"))
    return list(cross_val_predict(model, texts, categories, cv=LeaveOneOut()))
