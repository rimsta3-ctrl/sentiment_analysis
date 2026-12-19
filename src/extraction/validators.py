"""Checks a schema cannot express. Each returns error messages written for the model to act on.

An empty list means the output is accepted.
"""
import math
from itertools import combinations

from .amounts import find_currencies, find_money, find_numbers
from .schemas import Approver, Category, Condition, ExpenseRule, ReviewExtraction, RuleExtraction


# ------------------------------------------------------------------------ rules
def _interval(rule: ExpenseRule) -> tuple[float, float, bool, bool]:
    """(low, high, low_included, high_included) of the amounts the rule covers."""
    t = rule.threshold
    return {
        Condition.over: (t, math.inf, False, False),
        Condition.at_least: (t, math.inf, True, False),
        Condition.under: (0, t, True, False),
        Condition.up_to: (0, t, True, True),
        Condition.always: (0, math.inf, True, False),
    }[rule.condition]


def _overlap(a: ExpenseRule, b: ExpenseRule) -> bool:
    (alo, ahi, ali, ahi_in), (blo, bhi, bli, bhi_in) = _interval(a), _interval(b)
    low, high = max(alo, blo), min(ahi, bhi)
    if low != high:
        return low < high
    contains = lambda lo, hi, li, hi_in: (lo < low or li) and (low < hi or hi_in)  # noqa: E731
    return contains(alo, ahi, ali, ahi_in) and contains(blo, bhi, bli, bhi_in)


def _describe(rule: ExpenseRule) -> str:
    amount = "" if rule.threshold is None else f" {rule.threshold:g}"
    return f"{rule.category.value} {rule.condition.value}{amount} -> {rule.approver.value if rule.approver else None}"


def contradictions(rules: list[ExpenseRule]) -> list[str]:
    """Within one category: the same amounts sent to different approvers, or both auto-approved and not.

    Escalation is fine: 'over 50 -> manager' with 'over 200 -> director' is two tiers, not a conflict.
    """
    errors = []
    for a, b in combinations(rules, 2):
        if a.category != b.category or (a.currency and b.currency and a.currency != b.currency):
            continue
        if a == b:
            errors.append(f"duplicate rule: {_describe(a)}")
        elif a.approver != b.approver and (
            _interval(a) == _interval(b) or (Approver.auto in (a.approver, b.approver) and _overlap(a, b))
        ):
            errors.append(f"contradictory rules: '{_describe(a)}' and '{_describe(b)}' cover the same amounts")
    return errors


def validate_rules(text: str, result: RuleExtraction, allowed_categories: set[Category] | None = None) -> list[str]:
    errors = []
    numbers = [v for _, _, v in find_numbers(text)]
    currencies = find_currencies(text)
    comparable = []
    for i, rule in enumerate(result.rules):
        where = f"rules[{i}]"
        # Known to the schema is not enough: a company may not use every category.
        if allowed_categories is not None and rule.category not in allowed_categories:
            errors.append(f"{where}.category '{rule.category.value}' is not used by this company; "
                          f"allowed: {sorted(c.value for c in allowed_categories)}")
        if rule.condition is Condition.always:
            if rule.threshold is not None or rule.currency is not None:
                errors.append(f"{where}: condition 'always' must have threshold null and currency null")
            else:
                comparable.append(rule)
        elif rule.threshold is None:
            errors.append(f"{where}: condition '{rule.condition.value}' needs a threshold")
        elif not (math.isfinite(rule.threshold) and rule.threshold > 0):
            errors.append(f"{where}.threshold must be positive, got {rule.threshold:g}")
        else:
            comparable.append(rule)
            if not any(math.isclose(rule.threshold, n) for n in numbers):
                errors.append(f"{where}.threshold {rule.threshold:g} does not appear in the text")
        if rule.currency is not None and rule.currency.value not in currencies:
            errors.append(f"{where}.currency '{rule.currency.value}' is not mentioned in the text; use null")
    return errors + contradictions(comparable)


def rule_warnings(text: str, result: RuleExtraction) -> list[str]:
    """Not errors, but the person should look: an amount no rule uses may be a rule that got lost."""
    used = [r.threshold for r in result.rules if r.threshold is not None]
    return [f"the amount {v:g} in the text is not used by any rule" for _, _, v in find_money(text)
            if not any(math.isclose(v, t) for t in used)]


# ---------------------------------------------------------------------- reviews
def validate_review(text: str, result: ReviewExtraction) -> list[str]:
    errors = []
    names = [a.aspect.value for a in result.aspects]
    for name in sorted({n for n in names if names.count(n) > 1}):
        errors.append(f"aspect '{name}' is listed more than once; keep one entry per aspect")
    polarities = {a.sentiment.value for a in result.aspects} - {"neutral"}
    overall = result.overall.value
    if polarities == {"positive", "negative"} and overall == "neutral":
        errors.append("overall is 'neutral' but the aspects are both positive and negative; use 'mixed' or the verdict")
    if len(polarities) == 1 and {overall, *polarities} == {"positive", "negative"}:
        errors.append(f"overall is '{overall}' but every judged aspect is {polarities.pop()}; use 'mixed'")
    return errors
