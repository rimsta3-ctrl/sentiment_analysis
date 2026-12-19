"""Score extraction on the golden sets.

    python -m src.extraction.evaluate --task rule --system regex
    python -m src.extraction.evaluate --task rule --system gemini    # needs GOOGLE_API_KEY
    python -m src.extraction.evaluate --task rule --report-only

Model answers are cached in results/extraction/, so a run stopped by an API quota resumes where it
stopped. Delete the cache file after changing the prompt, schema or golden set.

Metrics
- JSON validity: the first answer parses and fits the schema, before any repair.
- Accepted: schema and validators pass, within the repair limit. Anything else counts as wrong below.
- Field match: share of golden fields with exactly the right value. Rules and aspects are first paired
  with their golden counterpart; a missing one gets all its fields wrong.
- Invented fields: share of predicted values for which the golden answer has no value at all (an extra
  rule or aspect, or a currency the text never named). A wrong value is an error, not an invention.
"""
import argparse
import json
import re
import time
from itertools import permutations
from pathlib import Path

from .baselines import REGEX_BASELINES, regex_category, tfidf_category_predictions
from .pipeline import extract
from .tasks import TASKS

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = {"rule": ROOT / "data/extraction/golden_rules.jsonl", "review": ROOT / "data/extraction/golden_reviews.jsonl"}
RESULTS_DIR = ROOT / "results" / "extraction"
RULE_FIELDS = ("category", "condition", "threshold", "currency", "approver")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------- scoring
def _pair(gold: list[dict], pred: list[dict]) -> list[tuple[dict | None, dict | None]]:
    """Pair golden and predicted rules so that as many fields as possible agree. Lists are short."""
    size = max(len(gold), len(pred))
    g, p = gold + [None] * (size - len(gold)), pred + [None] * (size - len(pred))
    if size > 6:  # avoid factorial blow-up on a runaway answer
        return list(zip(g, p))
    same = lambda a, b: sum(a[f] == b[f] for f in RULE_FIELDS) if a and b else 0  # noqa: E731
    return list(zip(g, max(permutations(p), key=lambda q: sum(map(same, g, q)))))


def score(task: str, gold: dict, pred: dict | None) -> dict:
    """Counts for one sentence: {"fields": {name: (correct, total)}, "invented", "predicted", "exact"}."""
    fields: dict[str, list[int]] = {}
    invented = predicted = 0

    def add(name, correct):
        pair = fields.setdefault(name, [0, 0])
        pair[0] += bool(correct)
        pair[1] += 1

    if task == "rule":
        pairs = _pair(gold["rules"], pred["rules"] if pred else [])
        for g, p in pairs:
            for f in RULE_FIELDS:
                if g is not None:
                    add(f, p is not None and p[f] == g[f])
                if p is not None and p[f] is not None:
                    predicted += 1
                    invented += g is None or g[f] is None
        exact = pred is not None and all(g == p for g, p in pairs)
    else:
        g = {a["aspect"]: a["sentiment"] for a in gold["aspects"]}
        p = {a["aspect"]: a["sentiment"] for a in pred["aspects"]} if pred else {}
        add("overall", pred is not None and pred["overall"] == gold["overall"])
        for aspect, sentiment in g.items():
            add("aspect found", aspect in p)
            add("aspect sentiment", p.get(aspect) == sentiment)
        predicted, invented = len(p), len(set(p) - set(g))
        exact = pred is not None and pred["overall"] == gold["overall"] and g == p
    return {"fields": fields, "invented": invented, "predicted": predicted, "exact": exact}


def aggregate(task: str, golden: list[dict], records: dict[str, dict]) -> dict:
    rows = [(g, records[g["id"]]) for g in golden if g["id"] in records]
    total = {"n": len(rows), "n_golden": len(golden), "fields": {}, "invented": 0, "predicted": 0, "exact": 0,
             "first_valid": 0, "accepted": 0, "repaired": 0, "wrong_ids": []}
    for g, r in rows:
        s = score(task, g["expected"], r["data"])
        for name, (c, t) in s["fields"].items():
            pair = total["fields"].setdefault(name, [0, 0])
            pair[0], pair[1] = pair[0] + c, pair[1] + t
        for key in ("invented", "predicted", "exact"):
            total[key] += s[key]
        total["first_valid"] += r["first_valid"]
        total["accepted"] += r["data"] is not None
        total["repaired"] += r["data"] is not None and r["attempts"] > 1
        if not s["exact"]:
            total["wrong_ids"].append(g["id"])
    return total


# ------------------------------------------------------------------------- runs
def run_regex(task: str, golden: list[dict]) -> dict[str, dict]:
    return {g["id"]: {"data": REGEX_BASELINES[task](g["text"]).model_dump(mode="json"), "first_valid": True, "attempts": 1}
            for g in golden}


RETRY_WAITS_S = (10, 30, 60)


def is_temporary(exc: Exception) -> bool:
    """Server overload, timeout or per-minute limit. A daily quota or a bad key will not fix itself."""
    text = f"{type(exc).__name__} {exc}"
    if re.search(r"per_?day", text, re.I):
        return False
    return bool(re.search(r"\b(?:429|500|502|503|504)\b|timeout|timed out", text, re.I))


def extract_with_retries(text: str, task, model, max_repairs: int):
    for wait in RETRY_WAITS_S:
        try:
            return extract(text, task, model, max_repairs)
        except Exception as exc:
            if not is_temporary(exc):
                raise
            print(f"  temporary API error ({str(exc)[:60]}...), retrying in {wait}s")
            time.sleep(wait)
    return extract(text, task, model, max_repairs)


def run_model(task: str, golden: list[dict], model, cache: Path, max_repairs: int = 2) -> dict[str, dict]:
    records = {r["id"]: r for r in read_jsonl(cache)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    for g in golden:
        if g["id"] in records:
            continue
        try:
            result = extract_with_retries(g["text"], TASKS[task], model, max_repairs)
        except Exception as exc:  # API failure: not the model's answer, so not scored; retried on the next run
            print(f"{g['id']}: stopped by API error: {exc}")
            break
        record = {"id": g["id"], "status": result.status, "first_valid": result.attempts[0].schema_valid,
                  "attempts": len(result.attempts), "data": result.data.model_dump(mode="json") if result.data else None,
                  "errors": [a.errors for a in result.attempts]}
        records[g["id"]] = record
        with cache.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{g['id']}: {result.status} in {len(result.attempts)} attempt(s)")
    return records


def category_comparison(golden: list[dict], records: dict[str, dict]) -> dict[str, tuple[int, int]]:
    """Category accuracy on the sentences that state rules for exactly one category."""
    rows = [(g, {r["category"] for r in g["expected"]["rules"]}) for g in golden]
    rows = [(g, next(iter(c))) for g, c in rows if len(c) == 1]
    texts, truth = [g["text"] for g, _ in rows], [c for _, c in rows]
    out = {"Regex": sum(regex_category(t) == c for t, c in zip(texts, truth)),
           "TF-IDF + LogReg (leave-one-out)": sum(p == c for p, c in zip(tfidf_category_predictions(texts, truth), truth))}
    out = {k: (v, len(rows)) for k, v in out.items()}
    done = [(records[g["id"]]["data"], c) for g, c in rows if g["id"] in records]
    if done:
        out["Gemini"] = (sum(bool(d) and {r["category"] for r in d["rules"]} == {c} for d, c in done), len(done))
    return out


# ----------------------------------------------------------------------- report
def _pct(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.0%})" if whole else "n/a"


def build_report(task: str, golden: list[dict], model_records: dict[str, dict], model_name: str) -> str:
    systems = {"Regex": aggregate(task, golden, run_regex(task, golden))}
    if model_records:
        systems[model_name] = aggregate(task, golden, model_records)
    lines = [f"# Extraction results: {task}", "", f"Golden set: {len(golden)} sentences.", ""]
    if not model_records:
        lines += ["_Gemini has not been run yet._", ""]
    lines += ["| Metric | " + " | ".join(systems) + " |", "|---" * (len(systems) + 1) + "|"]

    def row(label, value):
        lines.append(f"| {label} | " + " | ".join(value(name, s) for name, s in systems.items()) + " |")

    row("Sentences scored", lambda n, s: f"{s['n']}/{s['n_golden']}")
    row("JSON valid on the first answer", lambda n, s: "by construction" if n == "Regex" else _pct(s["first_valid"], s["n"]))
    row("Accepted by the validators", lambda n, s: "not applied" if n == "Regex" else _pct(s["accepted"], s["n"]))
    row("... of which after a repair", lambda n, s: "-" if n == "Regex" else str(s["repaired"]))
    row("Whole answer exactly right", lambda n, s: _pct(s["exact"], s["n"]))
    for f in systems["Regex"]["fields"]:
        row(f"Field: {f}", lambda n, s, f=f: _pct(*s["fields"].get(f, (0, 0))))
    row("Invented fields", lambda n, s: _pct(s["invented"], s["predicted"]))

    if task == "rule":
        lines += ["", "**Category field only** (sentences about a single category)", "", "| Model | Correct |", "|---|---|"]
        lines += [f"| {name} | {_pct(*v)} |" for name, v in category_comparison(golden, model_records).items()]

    tags = {g["id"]: g["tag"] for g in golden}
    lines += ["", "**Exactly right, by type of sentence**", "", "| Type | " + " | ".join(systems) + " |", "|---" * (len(systems) + 1) + "|"]
    scored = {"Regex": set(tags), model_name: set(model_records)}
    for tag in dict.fromkeys(tags.values()):
        cells = []
        for name, s in systems.items():
            ids = [i for i, t in tags.items() if t == tag and i in scored[name]]
            cells.append(_pct(sum(i not in s["wrong_ids"] for i in ids), len(ids)))
        lines.append(f"| {tag} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--system", choices=["regex", "gemini"], default="regex")
    parser.add_argument("--model", default=None, help="Gemini model name")
    parser.add_argument("--max-repairs", type=int, default=2)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    from .llm import DEFAULT_MODEL, GeminiModel
    golden = read_jsonl(GOLDEN[args.task])
    model = GeminiModel(args.model) if args.system == "gemini" and not args.report_only else None
    name = model.name if model else args.model or DEFAULT_MODEL
    cache = RESULTS_DIR / f"{args.task}_{name}.jsonl"
    records = run_model(args.task, golden, model, cache, args.max_repairs) if model else {r["id"]: r for r in read_jsonl(cache)}
    report = build_report(args.task, golden, records, name)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{args.task}.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
