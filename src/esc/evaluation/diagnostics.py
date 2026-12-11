"""Diagnostic metrics computed from the ranked ESC-50 predictions."""
import numpy as np
import pandas as pd

GROUPS = ["Animals", "Natural soundscapes", "Human non-speech",
          "Domestic sounds", "Exterior & urban"]


def annotate(predictions):
    """Recover fold and target from ESC-50's documented filename convention."""
    data = predictions.copy()
    fields = data.filename.str.extract(r"^([1-5])-\d+-[A-Z]+-(\d+)\.wav$")
    if fields.isna().any().any():
        raise ValueError("Invalid ESC-50 filename")
    data["fold"] = fields[0].astype(int)
    data["target"] = fields[1].astype(int)
    if not data.target.between(0, 49).all():
        raise ValueError("Invalid ESC-50 target")
    if data.groupby("target").true_class.nunique().max() != 1:
        raise ValueError("Inconsistent target labels")
    data["family"] = data.target.floordiv(10).map(dict(enumerate(GROUPS)))
    return data


def grouped_accuracy(data, key):
    return data.groupby(key, sort=False).correct.agg(
        samples="size", correct="sum", accuracy="mean").reset_index()


def rank_distribution(data):
    ranks = data[[f"top{i}_class" for i in range(1, 11)]].eq(data.true_class, axis=0)
    if ranks.sum(axis=1).gt(1).any():
        raise ValueError("Repeated true class in ranking")
    first = np.where(ranks.any(axis=1), ranks.to_numpy().argmax(axis=1) + 1, 11)
    counts = np.bincount(first, minlength=12)[1:]
    return pd.DataFrame({"rank": [str(i) for i in range(1, 11)] + ["Outside top 10"],
                         "clips": counts, "percent": 100 * counts / len(data)})


def error_pairs(data):
    return (data.loc[~data.correct].groupby(["true_class", "predicted_class"])
            .size().rename("clips").reset_index()
            .sort_values(["clips", "true_class", "predicted_class"],
                         ascending=[False, True, True]).reset_index(drop=True))


def class_metrics(data):
    labels = sorted(data.true_class.unique())
    matrix = pd.crosstab(data.true_class, data.predicted_class).reindex(
        index=labels, columns=labels, fill_value=0)
    tp = np.diag(matrix)
    support = matrix.sum(axis=1).to_numpy()
    predicted = matrix.sum(axis=0).to_numpy()
    precision = np.divide(tp, predicted, out=np.zeros(len(labels)), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros(len(labels)), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(len(labels)), where=(precision + recall) != 0)
    return pd.DataFrame({"class": labels, "support": support, "predicted": predicted,
                         "precision": precision, "recall": recall, "f1": f1})


def margin_curve(data):
    """Selective accuracy as a function of retained coverage, using cosine margin."""
    ranked = data.sort_values("margin", ascending=False)
    # Include complete groups of tied margins, rather than arbitrary tie breaks.
    ends = np.flatnonzero(~ranked.margin.duplicated(keep="last").to_numpy())
    return pd.DataFrame({"coverage": (ends + 1) / len(ranked),
                         "accuracy": ranked.correct.cumsum().to_numpy()[ends] / (ends + 1),
                         "threshold": ranked.margin.to_numpy()[ends]})
