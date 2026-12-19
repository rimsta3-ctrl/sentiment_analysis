"""
baseline_model.py

TF-IDF + Logistic Regression baseline for sentiment classification.
Fast to train, interpretable, and a solid sanity-check before the
transformer model.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import learning_curve

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import clean_series
from data_loader import load_splits
from evaluate import RESULTS_DIR, compute_metrics, record_run


def build_pipeline(max_features: int = 20000, ngram_range=(1, 2), C: float = 1.0) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=ngram_range,
                                   sublinear_tf=True, min_df=1)),
        ("clf", LogisticRegression(max_iter=2000, C=C, class_weight="balanced")),
    ])


def plot_learning_curve(pipeline, X, y, out_path: str = None, cv: int = 5):
    """
    Trains the pipeline on increasing subsets of the training data and plots
    train vs. cross-validation score, to check for over/underfitting and
    whether more data would likely help.
    """
    # Keep cv small enough, and the smallest training slice large enough,
    # that every fold still sees both classes (matters for tiny datasets).
    min_class_count = min(np.bincount(y))
    cv = max(2, min(cv, min_class_count))
    min_train_frac = min(1.0, max(0.3, 20 / len(X)))

    train_sizes, train_scores, val_scores = learning_curve(
        pipeline, X, y, cv=cv, scoring="f1",
        train_sizes=np.linspace(min_train_frac, 1.0, 6),
        n_jobs=-1, random_state=42,
    )
    train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
    val_mean, val_std = val_scores.mean(axis=1), val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(train_sizes, train_mean, "o-", label="Training F1")
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15)
    ax.plot(train_sizes, val_mean, "o-", label="Cross-val F1")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15)
    ax.set_xlabel("Training examples")
    ax.set_ylabel("F1 score")
    ax.set_title("Learning Curve")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=150)
        print(f"Learning curve saved to {out_path}")
    plt.close(fig)

    return train_sizes, train_mean, val_mean


def train_baseline(source: str = "sample", model_out: str = None,
                    val_size: float = 0.15, plot_curve: bool = True,
                    curve_out: str = "outputs/learning_curve.png",
                    c_grid=(0.25, 0.5, 1.0, 2.0, 4.0), run_test: bool = True,
                    results_dir: str = RESULTS_DIR):
    """
    Picks C on the validation set, then scores the chosen model on the test
    set once. Use run_test=False while experimenting.
    """
    train_df, val_df, test_df = load_splits(source, val_size=val_size)

    is_twitter = source == "twitter"
    clean_kwargs = {"remove_mentions": True, "remove_hashtag_symbol": True} if is_twitter else {}

    X_train, y_train = clean_series(train_df["text"], **clean_kwargs), train_df["label"]
    X_val, y_val = clean_series(val_df["text"], **clean_kwargs), val_df["label"]

    # --- model selection: validation only ---
    best = None
    for C in c_grid:
        candidate = build_pipeline(C=C).fit(X_train, y_train)
        metrics = compute_metrics(y_val, candidate.predict(X_val))
        print(f"C={C:<5} validation accuracy={metrics['accuracy']:.4f} f1={metrics['f1']:.4f}")
        if best is None or metrics["f1"] > best[2]["f1"]:
            best = (C, candidate, metrics)
    best_C, pipeline, val_metrics = best
    print(f"Selected C={best_C}")
    result = {"C": best_C, "validation": val_metrics}

    # --- final evaluation: the only use of the test set ---
    if run_test:
        proba = pipeline.predict_proba(clean_series(test_df["text"], **clean_kwargs))[:, 1]
        dataset = source if source in ("sample", "imdb", "twitter") else "custom"
        run = record_run("baseline", dataset, test_df["text"], test_df["label"], proba, val_metrics,
                         config={"C": best_C, "n_train": len(train_df), "n_val": len(val_df)},
                         results_dir=results_dir)
        result["test"] = run["test"]
        print(f"Test accuracy: {run['test']['accuracy']:.4f} | F1: {run['test']['f1']:.4f}")

    if plot_curve:
        # Learning curve is computed on train+val combined via internal CV folds.
        X_curve = pd.concat([X_train, X_val], ignore_index=True)
        y_curve = pd.concat([y_train, y_val], ignore_index=True)
        plot_learning_curve(build_pipeline(C=best_C), X_curve, y_curve, out_path=curve_out)

    if model_out:
        os.makedirs(os.path.dirname(os.path.abspath(model_out)), exist_ok=True)
        joblib.dump(pipeline, model_out)
        print(f"Model saved to {model_out}")

    return pipeline, result


# One file per dataset, so a smoke test on the sample never replaces the real model.
DEFAULT_MODEL_PATHS = {
    "imdb": "models/baseline_tfidf_logreg.joblib",
    "twitter": "models/baseline_twitter.joblib",
    "sample": "models/baseline_sample.joblib",
}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="sample", help="'sample', 'imdb', 'twitter', or a CSV path")
    parser.add_argument("--model-out", default=None, help="default: one file per dataset in models/")
    parser.add_argument("--no-curve", action="store_true", help="skip the learning curve plot")
    parser.add_argument("--skip-test", action="store_true", help="validation only; leaves the test set untouched")
    args = parser.parse_args()

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_out = args.model_out or DEFAULT_MODEL_PATHS.get(args.source, "models/baseline_custom.joblib")
    model_out = os.path.join(here, model_out)  # an absolute path wins over `here`

    train_baseline(source=args.source, model_out=model_out, plot_curve=not args.no_curve,
                   curve_out=os.path.join(here, "outputs/learning_curve.png"), run_test=not args.skip_test)
