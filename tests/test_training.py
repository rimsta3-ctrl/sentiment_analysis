import json

import pandas as pd
import pytest

import baseline_model
import data_loader
from evaluate import build_table


@pytest.fixture
def csv_path(tmp_path):
    rows = [(f"great wonderful film number {i}", "positive") for i in range(40)]
    rows += [(f"awful boring film number {i}", "negative") for i in range(40)]
    path = tmp_path / "reviews.csv"
    pd.DataFrame(rows, columns=["text", "label"]).to_csv(path, index=False)
    return str(path)


def test_splits_do_not_overlap(csv_path):
    train, val, test = (set(df["text"]) for df in data_loader.load_splits(csv_path))
    assert train and val and test
    assert not (train & val or train & test or val & test)


def test_training_rows_that_also_appear_in_test_are_dropped(monkeypatch):
    train = pd.DataFrame({"text": [f"t{i}" for i in range(40)] + ["shared"], "label": [0, 1] * 20 + [1]})
    test = pd.DataFrame({"text": ["shared", "other"], "label": [1, 0]})
    monkeypatch.setattr(data_loader, "load_data", lambda source: (train, test))
    tr, val, te = data_loader.load_splits("imdb")
    assert "shared" not in set(tr["text"]) | set(val["text"])
    assert len(te) == 2


def test_duplicate_and_conflicting_tweets_are_dropped():
    df = pd.DataFrame({"text": ["@a hello", "@b hello", "bye", "Bye"], "label": [1, 1, 0, 1]})
    assert data_loader._drop_duplicate_texts(df)["text"].tolist() == ["@a hello"]


def test_test_set_is_scored_once_and_only_after_selection(csv_path, tmp_path, monkeypatch):
    calls = []
    real = baseline_model.record_run
    monkeypatch.setattr(baseline_model, "record_run", lambda *a, **k: calls.append(1) or real(*a, **k))

    _, result = baseline_model.train_baseline(csv_path, plot_curve=False, run_test=False, results_dir=str(tmp_path))
    assert calls == [] and "test" not in result

    baseline_model.train_baseline(csv_path, plot_curve=False, results_dir=str(tmp_path))
    assert calls == [1]
    run = json.loads((tmp_path / "run_baseline_custom.json").read_text())
    assert sum(map(sum, run["confusion_matrix"])) == run["n_test"] == 16


def test_table_marks_missing_runs(tmp_path):
    assert build_table(str(tmp_path)).count("not run yet") == 4
