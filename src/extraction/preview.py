"""Show a person what was understood, and what it would do, before anything is saved."""
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .schemas import Approver, Category, Condition, ExpenseRule, ReviewExtraction, RuleExtraction

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "extraction"
_CONDITION_TEXT = {Condition.over: "over", Condition.at_least: "from", Condition.under: "under", Condition.up_to: "up to"}
# Strictest wins when several rules match. None = approval needed, approver not named.
_STRICTNESS = [Approver.auto, None, Approver.manager, Approver.finance, Approver.director]


def preview_rule(rule: ExpenseRule) -> str:
    what = "Any expense" if rule.category is Category.any else rule.category.value.replace("_", " ").capitalize()
    if rule.condition is not Condition.always:
        what += f" {_CONDITION_TEXT[rule.condition]} {rule.threshold:,.2f} {rule.currency.value if rule.currency else '(currency not stated)'}"
    if rule.approver is Approver.auto:
        return f"{what}: approved automatically"
    return f"{what}: needs approval from {rule.approver.value if rule.approver else '(approver not stated)'}"


def preview_rules(result: RuleExtraction) -> str:
    if not result.rules:
        return "No approval rule found. Nothing would be enforced."
    return "\n".join(f"{i}. {preview_rule(r)}" for i, r in enumerate(result.rules, 1))


def preview_review(result: ReviewExtraction) -> str:
    aspects = ", ".join(f"{a.aspect.value} {a.sentiment.value}" for a in result.aspects) or "no specific aspect"
    return f"Overall {result.overall.value}: {aspects}"


# --------------------------------------------------------------------- dry runs
@dataclass
class Decision:
    expense: dict
    outcome: str
    rule_numbers: list[int]


def _matches(rule: ExpenseRule, amount: float) -> bool:
    t = rule.threshold
    return {Condition.over: lambda: amount > t, Condition.at_least: lambda: amount >= t,
            Condition.under: lambda: amount < t, Condition.up_to: lambda: amount <= t,
            Condition.always: lambda: True}[rule.condition]()


def dry_run_rules(result: RuleExtraction, expenses: list[dict] | None = None) -> list[Decision]:
    """Apply the rules to sample expenses. Amounts are never converted between currencies."""
    expenses = load_sample("sample_expenses.json") if expenses is None else expenses
    decisions = []
    for expense in expenses:
        hits, incomparable = [], False
        for i, rule in enumerate(result.rules, 1):
            if rule.category not in (Category.any, Category(expense["category"])):
                continue
            if rule.currency and rule.currency.value != expense["currency"]:
                incomparable = True
            elif _matches(rule, expense["amount"]):
                hits.append((i, rule))
        if hits:
            strictest = max((r.approver for _, r in hits), key=_STRICTNESS.index)
            outcome = {Approver.auto: "approved automatically", None: "approval needed (approver not stated)"}.get(
                strictest) or f"{strictest.value} approval"
        else:
            outcome = "other currency, check by hand" if incomparable else "no rule applies"
        decisions.append(Decision(expense, outcome, [i for i, _ in hits]))
    return decisions


def format_decisions(decisions: list[Decision]) -> str:
    rows = [(d.expense["description"], d.expense["category"], f"{d.expense['amount']:,.2f} {d.expense['currency']}",
             d.outcome, ", ".join(map(str, d.rule_numbers)) or "-") for d in decisions]
    rows.insert(0, ("Expense", "Category", "Amount", "Outcome", "Rule"))
    widths = [max(len(r[c]) for r in rows) for c in range(5)]
    return "\n".join("  ".join(cell.ljust(w) for cell, w in zip(r, widths)).rstrip() for r in rows)


def summarize_reviews(results: list[ReviewExtraction]) -> str:
    """The review counterpart of the dry run: what a set of reviews adds up to, per aspect."""
    counts: dict[str, Counter] = {}
    for result in results:
        for a in result.aspects:
            counts.setdefault(a.aspect.value, Counter())[a.sentiment.value] += 1
    overall = Counter(r.overall.value for r in results)
    lines = ["Overall: " + ", ".join(f"{n} {k}" for k, n in overall.most_common())]
    lines += [f"{aspect}: +{c['positive']} / -{c['negative']} / ={c['neutral']}"
              for aspect, c in sorted(counts.items(), key=lambda kv: -sum(kv[1].values()))]
    return "\n".join(lines)


def load_sample(name: str) -> list:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
