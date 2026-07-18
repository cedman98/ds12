"""Load trained artifacts and predict genres for a description (§7).

Companion to fit.py. The default model is logreg (best micro/macro-F1 in
results.json), but any trained model can be loaded by name.
"""

from pathlib import Path

from joblib import load

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


class GenrePredictor:
    def __init__(self, model_name: str = "logreg", artifacts: Path = ARTIFACTS) -> None:
        self.vectorizer = load(artifacts / "vectorizer.joblib")
        self.mlb = load(artifacts / "label_binarizer.joblib")
        self.model = load(artifacts / f"{model_name}.joblib")
        self.labels: list[str] = list(self.mlb.classes_)

    def _label_scores(self, X) -> list[float]:
        # LinearSVC/LogReg expose decision_function; MultinomialNB only proba.
        try:
            return list(self.model.decision_function(X)[0])
        except AttributeError:
            return list(self.model.predict_proba(X)[0])

    def predict(self, description: str) -> dict:
        """Return the predicted genre set plus every label ranked by score.
        Guarantees at least one genre (the top-scoring one) so the UI is never
        blank on a confidently-none prediction."""
        X = self.vectorizer.transform([description])
        on = self.model.predict(X)[0]
        predicted = [label for label, flag in zip(self.labels, on) if flag]

        ranked = sorted(
            zip(self.labels, self._label_scores(X)),
            key=lambda pair: pair[1], reverse=True,
        )
        if not predicted:
            predicted = [ranked[0][0]]
        return {
            "predicted": predicted,
            "ranked": [(label, round(float(score), 4)) for label, score in ranked],
        }


if __name__ == "__main__":
    predictor = GenrePredictor()
    samples = [
        "A young wizard discovers a magical school and battles a dark lord.",
        "A detective investigates a gruesome murder in Victorian London.",
        "A sweeping romance blossoms between two rivals over one summer.",
    ]
    for text in samples:
        out = predictor.predict(text)
        print(f"\n{text}")
        print(f"  -> {out['predicted']}")
        print(f"  top: {out['ranked'][:4]}")
