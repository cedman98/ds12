"""Train the multi-label genre classifiers and write artifacts + report (§7).

Task: predict a book's Goodreads genres from its description (multi-label).
scikit-learn is allowed here (and only here, §3).

Choices, all recorded in results.json so the README can quote rather than
hardcode:
  * Labels: the top-12 most frequent genres, after removing Goodreads
    format/shelf tags that are not genres (see LABEL_BLOCKLIST).
  * Features: TF-IDF over descriptions.
  * Models: Multinomial NB, Logistic Regression, Linear SVM — each One-vs-Rest
    for multi-label output. All three are reported.
  * Metrics: per-class precision/recall/F1 + micro-F1 + macro-F1. Accuracy is
    meaningless on imbalanced multi-label data, so we do not report it.
  * Reproducibility: fixed seed; the exact train/test doc-id split is saved.
"""

import json
from collections import Counter
from pathlib import Path

from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

from ..ingest.merge import read_corpus

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"

# Goodreads shelves that ride the frequency list but are not genres.
LABEL_BLOCKLIST = {"Audiobook", "Novels"}
N_LABELS = 12
RANDOM_SEED = 42
TEST_SIZE = 0.2


def select_labels(books, n: int = N_LABELS) -> list[str]:
    counts = Counter(
        g for b in books for g in b.genres if g not in LABEL_BLOCKLIST
    )
    return [g for g, _ in counts.most_common(n)]


def build_dataset(books, labels: list[str]):
    """Keep books with a description and >=1 in-label genre. `strat` is the
    book's highest-ranked in-label genre, used as a single-label proxy for
    stratifying the multi-label split."""
    label_set = set(labels)
    X, Y, strat, ids = [], [], [], []
    for b in books:
        in_labels = [g for g in b.genres if g in label_set]
        if not b.description or not in_labels:
            continue
        X.append(b.description)
        Y.append(in_labels)
        strat.append(in_labels[0])
        ids.append(b.doc_id)
    return X, Y, strat, ids


def _build_models() -> dict:
    # One-vs-Rest wraps a binary classifier per label -> multi-label output.
    return {
        "naive_bayes": OneVsRestClassifier(MultinomialNB()),
        "logreg": OneVsRestClassifier(
            LogisticRegression(max_iter=1000, class_weight="balanced")
        ),
        "linear_svm": OneVsRestClassifier(
            LinearSVC(class_weight="balanced")
        ),
    }


def main() -> dict:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    books = read_corpus()
    labels = select_labels(books)
    X, Y, strat, ids = build_dataset(books, labels)

    mlb = MultiLabelBinarizer(classes=labels)
    Y_bin = mlb.fit_transform(Y)

    idx = list(range(len(X)))
    idx_tr, idx_te = train_test_split(
        idx, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=strat
    )

    vectorizer = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), min_df=5,
        max_features=20000, sublinear_tf=True,
    )
    X_tr = vectorizer.fit_transform([X[i] for i in idx_tr])
    X_te = vectorizer.transform([X[i] for i in idx_te])
    Y_tr, Y_te = Y_bin[idx_tr], Y_bin[idx_te]

    results = {}
    for name, model in _build_models().items():
        model.fit(X_tr, Y_tr)
        Y_pred = model.predict(X_te)
        report = classification_report(
            Y_te, Y_pred, target_names=labels, output_dict=True, zero_division=0
        )
        results[name] = {
            "micro_f1": round(f1_score(Y_te, Y_pred, average="micro", zero_division=0), 4),
            "macro_f1": round(f1_score(Y_te, Y_pred, average="macro", zero_division=0), 4),
            "per_class": {
                label: {m: round(report[label][m], 4)
                        for m in ("precision", "recall", "f1-score", "support")}
                for label in labels
            },
        }
        dump(model, ARTIFACTS / f"{name}.joblib")

    dump(vectorizer, ARTIFACTS / "vectorizer.joblib")
    dump(mlb, ARTIFACTS / "label_binarizer.joblib")

    summary = {
        "task": "multi-label genre classification from description",
        "labels": labels,
        "label_blocklist": sorted(LABEL_BLOCKLIST),
        "n_labels": len(labels),
        "n_examples": len(X),
        "n_train": len(idx_tr),
        "n_test": len(idx_te),
        "random_seed": RANDOM_SEED,
        "vectorizer": "TfidfVectorizer(1-2gram, min_df=5, max_features=20000, sublinear_tf)",
        "models": results,
    }
    with (ARTIFACTS / "results.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    # Save the exact split so results are reproducible (§7).
    with (ARTIFACTS / "split.json").open("w", encoding="utf-8") as fh:
        json.dump({"train_ids": [ids[i] for i in idx_tr],
                   "test_ids": [ids[i] for i in idx_te]}, fh)
    return summary


if __name__ == "__main__":
    summary = main()
    print(f"labels ({summary['n_labels']}): {summary['labels']}")
    print(f"examples: {summary['n_examples']} "
          f"(train {summary['n_train']} / test {summary['n_test']})\n")
    print(f"{'model':14} {'micro-F1':>9} {'macro-F1':>9}")
    for name, r in summary["models"].items():
        print(f"{name:14} {r['micro_f1']:>9} {r['macro_f1']:>9}")
