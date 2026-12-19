"""Try it on one text:

    python -m src.extraction rule "Meals over 50 euros need manager approval."
    python -m src.extraction review "Great food but the service was slow."
    python -m src.extraction review --sample          # 10 sample reviews, summarised per aspect
    python -m src.extraction rule "..." --regex       # baseline, no API key needed
"""
import argparse
import sys

from .baselines import REGEX_BASELINES
from .llm import GeminiModel
from .pipeline import extract
from .preview import (dry_run_rules, format_decisions, load_sample, preview_review, preview_rules,
                      summarize_reviews)
from .tasks import TASKS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=sorted(TASKS))
    parser.add_argument("text", nargs="?")
    parser.add_argument("--sample", action="store_true", help="review only: run the 10 sample reviews")
    parser.add_argument("--regex", action="store_true", help="use the regex baseline instead of Gemini")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    if args.sample and args.task != "review":
        parser.error("--sample is for reviews; rules always get a dry run on the sample expenses")
    if bool(args.text) == args.sample:
        parser.error("give a text, or --sample")

    model = None if args.regex else GeminiModel(args.model)
    results = []
    for text in load_sample("sample_reviews.json") if args.sample else [args.text]:
        if model is None:
            data = REGEX_BASELINES[args.task](text)
        else:
            result = extract(text, TASKS[args.task], model)
            for warning in result.warnings:
                print(f"Warning: {warning}")
            data = result.data
            if data is None:
                print(f"NEEDS REVIEW after {len(result.attempts)} attempts: {text}")
                print("\n".join(f"- {e}" for e in result.errors))
                continue
        results.append(data)
        if args.sample:
            print(f"{text}\n  -> {preview_review(data)}")
        else:
            print(data.model_dump_json(indent=2))
            print("\nPreview\n" + (preview_rules(data) if args.task == "rule" else preview_review(data)))
    if args.sample and results:
        print("\nSummary\n" + summarize_reviews(results))
    if args.task == "rule" and results:
        print("\nDry run on 10 sample expenses\n" + format_decisions(dry_run_rules(results[0])))
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
