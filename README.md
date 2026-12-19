# NLP Sentiment Analysis and Structured Extraction

[![CI](https://github.com/rimsta3-ctrl/sentiment_analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/rimsta3-ctrl/sentiment_analysis/actions/workflows/ci.yml)

Two related pieces:

1. **Sentiment classification**: TF-IDF + logistic regression against a fine-tuned DistilBERT, on IMDB reviews and on tweets, served by a FastAPI app.
2. **Structured extraction** (`src/extraction`): an LLM turns a review or an expense-policy sentence into validated JSON, with a bounded repair loop and a golden set.

## Results: sentiment

| Dataset | Model | Test size | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| IMDB | TF-IDF + LogReg | 25,000 | 89.9% | 89.8% | 90.1% | 89.9% |
| IMDB | DistilBERT | 25,000 | 91.0% | 90.0% | 92.3% | 91.1% |
| Twitter | TF-IDF + LogReg | 1,871 | 75.4% | 76.1% | 71.9% | 73.9% |
| Twitter | DistilBERT | 1,871 | 80.2% | 79.2% | 80.2% | 79.7% |

DistilBERT gains 1.1 points of accuracy on IMDB and 4.8 points on Twitter. On long reviews, word counts already carry most of the signal, so the much cheaper baseline is close. DistilBERT reads only the first 256 tokens of each review.

`notebooks/train_distilbert_colab.ipynb` reproduces the IMDB and DistilBERT runs on a GPU. `python src/evaluate.py` rebuilds the table in `results/results.md`.

| IMDB, DistilBERT | Twitter, DistilBERT |
|---|---|
| ![Confusion matrix of DistilBERT on IMDB](results/confusion_transformer_imdb.png) | ![Confusion matrix of DistilBERT on Twitter](results/confusion_transformer_twitter.png) |

### How the evaluation works

- **Three splits.** Train fits the model, validation picks the hyperparameter (baseline) or the epoch (DistilBERT), and test is scored once at the end. `--skip-test` leaves the test set alone while experimenting.
- **Same rows for both models.** Both call `load_splits`.
- **No label leak in the tweets.** NLTK's `twitter_samples` was labelled by emoticon: on the raw text, the rule "contains `:(`" alone reaches 99.98% accuracy. The emoticons are removed, so the score measures language.
- **No duplicates across splits.** Tweets that are identical after cleaning are kept once (10,000 become 9,352). Reviews present in both IMDB files are removed from train.

### Error analysis

30 random test errors per run, read one by one. Examples and notes are in `results/errors_*.md` and `.csv`.

| Cause | IMDB, TF-IDF | IMDB, DistilBERT | Twitter, TF-IDF | Twitter, DistilBERT |
|---|---|---|---|---|
| Mixed opinion | 15 | 9 | 1 | 5 |
| Clear cue that the model missed | 11 | 8 | 6 | 7 |
| Verdict after the 256-token limit | - | 7 | - | - |
| No signal in the text | 2 | 3 | 14 | 10 |
| Label looks wrong | 1 | 2 | 3 | 6 |
| Sarcasm | 1 | 1 | 3 | 2 |
| Negation | 0 | 0 | 2 | 0 |
| Not English | 0 | 0 | 1 | 0 |

- **IMDB:** mixed reviews are the main difficulty. 18 of the 30 sampled DistilBERT errors are longer than 256 tokens, and in 7 of them the verdict is in the part it never reads. A longer `--max-length` is the first thing to try, on validation.
- **Twitter:** about half of the sampled errors have no readable sentiment without the emoticon, or a label that looks wrong. That limits any model on this data.
- The samples are small (30 per run) and the causes are one reader's judgement, so read them as tendencies.

```bash
python src/error_analysis.py sample --run transformer_imdb   # 30 errors with an empty `cause` column
python src/error_analysis.py report --run transformer_imdb   # after filling it in
```

## Setup

```bash
pip install -r requirements.txt       # everything
pip install -r requirements-dev.txt   # tests only, no torch
pytest
```

## Training and prediction

```bash
python src/baseline_model.py --source sample      # smoke test on 40 reviews
python src/baseline_model.py --source imdb
python src/baseline_model.py --source twitter
python src/transformer_model.py --source imdb --epochs 2
python src/transformer_model.py --source twitter --epochs 3
python src/predict.py --model baseline --text "This movie was absolutely incredible!"
```

`--source` also accepts a CSV with `text` and `label` columns.

## API

```bash
uvicorn src.api:app --reload --port 8000     # docs at http://localhost:8000/docs
```

| Endpoint | Body | Limits |
|---|---|---|
| `POST /predict` | `{"text": "...", "model": "baseline"}` | 1 to 5,000 characters |
| `POST /predict/batch` | `{"texts": ["...", "..."], "model": "baseline"}` | 1 to 32 texts |
| `GET /health` | | |

`model` is `transformer` by default, and returns 503 until `models/distilbert_sentiment` exists. Invalid input returns 422. There is no authentication or rate limiting.

```bash
docker build -t sentiment-api .              # runs as uid 10001, not root
docker run -p 8000:8000 sentiment-api
docker build --build-arg WITH_TRANSFORMER=true -t sentiment-api .
```

On every push, GitHub Actions runs the tests, builds the image, checks that it is not root and calls the API.

## Structured extraction

```bash
python -m src.extraction rule "Meals over 50 euros need manager approval."
python -m src.extraction review "Great food but the service was slow."
python -m src.extraction review --sample     # 10 sample reviews, summarised per aspect
```

Gemini needs `GOOGLE_API_KEY` (see `.env.example`). Add `--regex` to try the baseline without a key.

```json
{"overall": "mixed", "aspects": [{"aspect": "food", "sentiment": "positive"}, {"aspect": "service", "sentiment": "negative"}]}
{"rules": [{"category": "meals", "condition": "over", "threshold": 50, "currency": "EUR", "approver": "manager"}]}
```

Rules come as a list because one sentence can state several, or none.

```
text -> Gemini (JSON schema) -> Pydantic -> validators -> preview + dry run
              ^                     |            |
              +---- errors, at most 2 repairs ---+----> needs_review
```

- **Schema** (`schemas.py`): closed lists of values; unknown fields are rejected.
- **Validators** (`validators.py`): category used by the company, positive threshold, threshold and currency actually present in the text, no duplicate or contradictory rules, overall sentiment consistent with the aspects.
- **Repair loop** (`pipeline.py`): the errors go back to the model at most 2 times (3 is the hard limit). After that the result is `needs_review` and no object is returned.
- **Preview and dry run** (`preview.py`): the rule in plain words, then its effect on 10 sample expenses. The strictest matching rule wins, and currencies are never converted.

### Results: extraction

40 hand-written sentences per task, in `data/extraction/`. Gemini has not been run yet.

| | Rules: regex | Reviews: regex |
|---|---|---|
| Whole answer exactly right | 31/40 (78%) | 22/40 (55%) |
| Invented fields | 0/137 (0%) | 2/53 (4%) |

Category field, on the 34 sentences about one category: regex 32/34, TF-IDF + logistic regression 13/34 (leave-one-out; about four examples per category is far too few for it).

```bash
python -m src.extraction.evaluate --task rule --system gemini
python -m src.extraction.evaluate --task review --system gemini
```

This writes JSON validity, exact match per field and the share of invented fields to `results/extraction/`. An interrupted run resumes where it stopped.

### Limits

- The golden sets are small, and the regex rules were written alongside them, so the baseline score is optimistic.
- A rule has one condition and one approver: "between 50 and 200" or "manager and finance" cannot be expressed exactly.
- Amounts written as words are only recognised in English.
