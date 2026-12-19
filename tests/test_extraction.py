import json

import pytest

from src.extraction import evaluate
from src.extraction.amounts import find_currencies, find_money, find_numbers
from src.extraction.pipeline import extract
from src.extraction.preview import dry_run_rules, load_sample, preview_rules, summarize_reviews
from src.extraction.schemas import Category, ReviewExtraction, RuleExtraction
from src.extraction.tasks import REVIEW, RULE, TASKS
from src.extraction.validators import validate_review, validate_rules

TEXT = "Meals over 50 euros need manager approval."


def rule(category="meals", condition="over", threshold=50, currency="EUR", approver="manager"):
    return dict(category=category, condition=condition, threshold=threshold, currency=currency, approver=approver)


def rules(*items):
    return RuleExtraction.model_validate({"rules": list(items)})


GOOD = json.dumps({"rules": [rule()]})


class FakeModel:
    """Returns scripted answers in order and records what it was sent."""

    def __init__(self, *answers):
        self.answers, self.messages = list(answers), []

    def generate(self, system, user, schema):
        self.messages.append(user)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


# ---------------------------------------------------------------------- amounts
@pytest.mark.parametrize("text,value", [
    ("1,000 euros", 1000), ("1.000 euros", 1000), ("1 000 euros", 1000), ("1.250,00 €", 1250), ("$1,250.75", 1250.75),
    ("12.50 eur", 12.5), ("2k USD", 2000), ("fifty euros", 50), ("a hundred and twenty dollars", 120),
    ("two thousand five hundred pounds", 2500),
])
def test_amount_formats(text, value):
    assert [v for _, _, v in find_money(text)] == [value]


def test_numbers_without_currency_are_not_money():
    assert find_money("within 30 days") == []
    assert [v for _, _, v in find_numbers("within 30 days")] == [30]


def test_currencies():
    assert find_currencies("50€ or $60") == {"EUR", "USD"}
    assert find_currencies("the Europe team") == set()


# ------------------------------------------------------------------- validators
@pytest.mark.parametrize("item,message", [
    (rule(threshold=0), "must be positive"),
    (rule(threshold=-50), "must be positive"),
    (rule(threshold=60), "does not appear"),
    (rule(threshold=None), "needs a threshold"),
    (rule(currency="USD"), "not mentioned"),
    (rule(condition="always"), "must have threshold null"),
])
def test_bad_rules_are_rejected(item, message):
    errors = validate_rules(TEXT, rules(item))
    assert any(message in e for e in errors), errors


def test_category_must_be_used_by_the_company():
    assert validate_rules(TEXT, rules(rule()), {Category.meals}) == []
    assert "not used by this company" in validate_rules(TEXT, rules(rule()), {Category.flights})[0]


TIERS = "50 euros 200 euros"


@pytest.mark.parametrize("a,b,conflict", [
    (rule(), rule(threshold=200, approver="director"), False),                       # escalation
    (rule(), rule(approver="director"), True),                                       # same amounts, two approvers
    (rule(), rule(), True),                                                          # duplicate
    (rule(approver="auto", condition="under"), rule(condition="at_least"), False),   # they meet exactly at 50
    (rule(approver="auto", condition="up_to"), rule(condition="at_least"), True),    # both cover 50
    (rule(approver="auto", condition="up_to", threshold=200), rule(), True),
    (rule(), rule(category="flights", approver="director"), False),
])
def test_contradictions(a, b, conflict):
    for pair in ((a, b), (b, a)):
        assert bool(validate_rules(TIERS, rules(*pair))) is conflict


@pytest.mark.parametrize("overall,aspects,valid", [
    ("mixed", {"food": "positive", "service": "negative"}, True),
    ("neutral", {"food": "positive", "service": "negative"}, False),
    ("positive", {"food": "negative"}, False),
    ("positive", {}, True),
])
def test_review_consistency(overall, aspects, valid):
    review = ReviewExtraction.model_validate(
        {"overall": overall, "aspects": [{"aspect": a, "sentiment": s} for a, s in aspects.items()]})
    assert (validate_review("", review) == []) is valid


# ------------------------------------------------------------------ repair loop
def test_accepts_a_good_first_answer():
    result = extract(TEXT, RULE, FakeModel(GOOD))
    assert result.status == "ok" and len(result.attempts) == 1 and result.warnings == []


@pytest.mark.parametrize("bad,hint", [
    ("not json", "JSON"),
    (json.dumps({"rules": [rule(category="snacks")]}), "category"),
    (json.dumps({"rules": [{**rule(), "deadline": "monday"}]}), "deadline"),
    (json.dumps({"rules": [rule(threshold=500)]}), "does not appear"),
])
def test_errors_go_back_to_the_model(bad, hint):
    model = FakeModel(bad, GOOD)
    result = extract(TEXT, RULE, model)
    assert result.status == "ok" and len(result.attempts) == 2
    assert bad in model.messages[1] and hint in model.messages[1].split("It was rejected:")[1]


def test_repairs_are_bounded():
    model = FakeModel(*["{}"] * 10)
    result = extract(TEXT, RULE, model, max_repairs=2)
    assert result.status == "needs_review" and result.data is None and result.errors
    assert len(model.messages) == 3
    with pytest.raises(ValueError):
        extract(TEXT, RULE, model, max_repairs=4)


def test_api_errors_are_not_treated_as_bad_answers():
    with pytest.raises(ConnectionError):
        extract(TEXT, RULE, FakeModel(ConnectionError("quota")))


def test_lost_rule_gives_a_warning():
    result = extract("Meals over 50 euros need manager approval, gyms over 30 euros too.", RULE, FakeModel(GOOD))
    assert result.status == "ok" and "30" in result.warnings[0]


def test_review_example():
    answer = {"overall": "mixed", "aspects": [{"aspect": "food", "sentiment": "positive"},
                                              {"aspect": "service", "sentiment": "negative"}]}
    result = extract("Great food but the service was slow.", REVIEW, FakeModel(json.dumps(answer)))
    assert result.data.model_dump(mode="json") == answer


# ------------------------------------------------------------ preview and dry run
def test_preview():
    assert preview_rules(rules(rule())) == "1. Meals over 50.00 EUR: needs approval from manager"
    assert "Nothing would be enforced" in preview_rules(rules())


def test_dry_run_on_the_sample_expenses():
    decisions = dry_run_rules(rules(rule(), rule(threshold=200, approver="director")))
    outcome = {d.expense["description"]: d.outcome for d in decisions}
    assert len(decisions) == 10
    assert outcome["Team lunch"] == "no rule applies"
    assert outcome["Client dinner"] == "no rule applies"  # exactly 50 is not over 50
    assert outcome["Project kick-off dinner"] == "director approval"  # both match, strictest wins
    assert outcome["Printer paper"] == "no rule applies"


def test_dry_run_does_not_convert_currencies():
    decisions = dry_run_rules(rules(rule(category="flights", threshold=500, approver="finance")))
    outcome = {d.expense["description"]: d.outcome for d in decisions}
    assert outcome["Flight Paris-Stockholm"] == "finance approval"
    assert outcome["Flight to New York"] == "other currency, check by hand"


def test_review_summary():
    reviews = [ReviewExtraction.model_validate({"overall": s, "aspects": [{"aspect": "food", "sentiment": s}]})
               for s in ("positive", "positive", "negative")]
    assert summarize_reviews(reviews) == "Overall: 2 positive, 1 negative\nfood: +2 / -1 / =0"


# ------------------------------------------------------------ golden set and scoring
@pytest.mark.parametrize("task", sorted(TASKS))
def test_golden_set_is_consistent(task):
    golden = evaluate.read_jsonl(evaluate.GOLDEN[task])
    assert 30 <= len(golden) <= 50
    assert len({g["id"] for g in golden}) == len({g["text"] for g in golden}) == len(golden)
    for g in golden:
        data = TASKS[task].schema.model_validate(g["expected"])
        assert TASKS[task].validate(g["text"], data) == [], g["id"]
        assert g["text"] not in TASKS[task].prompt, "golden sentence leaked into the prompt"
        assert evaluate.score(task, g["expected"], g["expected"])["exact"]


def test_sample_files_have_ten_items():
    assert len(load_sample("sample_expenses.json")) == len(load_sample("sample_reviews.json")) == 10


def test_wrong_is_not_invented():
    gold = {"rules": [rule(currency=None)]}
    wrong = evaluate.score("rule", gold, {"rules": [rule(currency=None, approver="director")]})
    assert wrong["invented"] == 0 and wrong["fields"]["approver"] == [0, 1]
    invented = evaluate.score("rule", gold, {"rules": [rule()]})
    assert (invented["invented"], invented["predicted"]) == (1, 5)
    extra = evaluate.score("rule", {"rules": []}, {"rules": [rule()]})
    assert extra["invented"] == 5 and not extra["exact"]


def test_rejected_answer_scores_zero():
    s = evaluate.score("rule", {"rules": [rule()]}, None)
    assert all(correct == 0 for correct, _ in s["fields"].values()) and not s["exact"]


def test_rule_order_does_not_matter():
    a, b = rule(), rule(threshold=200, approver="director")
    assert evaluate.score("rule", {"rules": [a, b]}, {"rules": [b, a]})["exact"]


def test_integer_and_float_thresholds_are_equal():
    assert evaluate.score("rule", {"rules": [rule(threshold=50)]}, {"rules": [rule(threshold=50.0)]})["exact"]


def test_interrupted_run_resumes(tmp_path):
    golden = [{"id": "1", "tag": "t", "text": TEXT, "expected": {"rules": [rule()]}},
              {"id": "2", "tag": "t", "text": TEXT, "expected": {"rules": [rule()]}}]
    cache = tmp_path / "cache.jsonl"
    assert set(evaluate.run_model("rule", golden, FakeModel(GOOD, ConnectionError("quota")), cache)) == {"1"}
    model = FakeModel(GOOD)
    assert set(evaluate.run_model("rule", golden, model, cache)) == {"1", "2"}
    assert len(model.messages) == 1


@pytest.mark.parametrize("message,calls", [
    ("504 DEADLINE_EXCEEDED", 2),
    ("429 RESOURCE_EXHAUSTED GenerateRequestsPerMinute", 2),
    ("429 RESOURCE_EXHAUSTED GenerateRequestsPerDay", 1),
    ("400 API key not valid", 1),
])
def test_only_temporary_api_errors_are_retried(tmp_path, monkeypatch, message, calls):
    monkeypatch.setattr(evaluate.time, "sleep", lambda s: None)
    golden = [{"id": "1", "tag": "t", "text": TEXT, "expected": {"rules": [rule()]}}]
    model = FakeModel(RuntimeError(message), GOOD)
    records = evaluate.run_model("rule", golden, model, tmp_path / "cache.jsonl")
    assert len(model.messages) == calls
    assert bool(records) is (calls == 2)
