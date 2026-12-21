"""Detailed classification error analysis.

Problem
-------
Overall accuracy can hide weak classes, systematic confusions and ambiguous
rankings.

Approach
--------
Group the ESC-50 labels by family and fold, derive per-class precision, recall
and F1, and analyze ranked recognition and similarity margins.

Workflow
--------
Recover metadata identifiers, aggregate counts, compute confusion statistics
and construct a descriptive coverage curve.
"""
import numpy as np
import pandas as pd

GROUPS = ["Animals", "Natural soundscapes", "Human non-speech",
          "Domestic sounds", "Exterior & urban"]


def annotate(predictions: pd.DataFrame) -> pd.DataFrame:
    """Recover fold and class target from ESC-50 filenames; return a copy with sound family labels.

    Parameters
    ----------
    predictions : DataFrame
        ESC-50 filenames and true_class labels, one row per recording.

    Returns
    -------
    DataFrame
        Copy with fold, target and sound family derived from the ESC-50
        identifiers.

    Raises
    ------
    ValueError
        A filename is invalid, the target is outside 0 to 49 or target labels
        disagree.
    """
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


def grouped_accuracy(data: pd.DataFrame, key: str) -> pd.DataFrame:
    """Aggregate sample counts, correct counts and accuracy by the requested metadata column.

    Parameters
    ----------
    data : DataFrame
        One row per clip with a Boolean correct flag and the grouping column.
    key : str
        Metadata column defining the groups, for example fold.

    Returns
    -------
    DataFrame
        Sample count, number correct and recognition rate for each group.
    """
    return data.groupby(key, sort=False).correct.agg(
        samples="size", correct="sum", accuracy="mean").reset_index()


def rank_distribution(data: pd.DataFrame) -> pd.DataFrame:
    """Count the rank at which the true label is retrieved.

    Parameters
    ----------
    data : DataFrame
        Predictions with true labels and ten distinct ranked labels per clip.

    Returns
    -------
    DataFrame
        Counts and percentages at ranks 1–10 and outside the Top-10.
    """
    ranks = data[[f"top{i}_class" for i in range(1, 11)]].eq(data.true_class, axis=0)
    if ranks.sum(axis=1).gt(1).any():
        raise ValueError("Repeated true class in ranking")
    # Use rank 11 as the explicit outside-Top-10 category.
    first = np.where(ranks.any(axis=1), ranks.to_numpy().argmax(axis=1) + 1, 11)
    counts = np.bincount(first, minlength=12)[1:]
    return pd.DataFrame({"rank": [str(i) for i in range(1, 11)] + ["Outside top 10"],
                         "clips": counts, "percent": 100 * counts / len(data)})


def error_pairs(data: pd.DataFrame) -> pd.DataFrame:
    """Count incorrect true-to-predicted label pairs, sorted by frequency and label.

    Parameters
    ----------
    data : DataFrame
        Rows with true_class, predicted_class and a Boolean correct flag.

    Returns
    -------
    DataFrame
        Observed misclassification pairs ordered by decreasing frequency.
    """
    return (data.loc[~data.correct].groupby(["true_class", "predicted_class"])
            .size().rename("clips").reset_index()
            .sort_values(["clips", "true_class", "predicted_class"],
                         ascending=[False, True, True]).reset_index(drop=True))


def class_metrics(data: pd.DataFrame) -> pd.DataFrame:
    """Measure class-specific recognition performance.

    Parameters
    ----------
    data : DataFrame
        Ground-truth and Top-1 predicted labels.

    Returns
    -------
    DataFrame
        Support, predicted count, precision, recall and F1 per class.
        Undefined ratios with zero denominators are represented by zero.
    """
    labels = sorted(data.true_class.unique())
    matrix = pd.crosstab(data.true_class, data.predicted_class).reindex(
        index=labels, columns=labels, fill_value=0)
    # Rows are true classes; columns are predicted classes.
    tp = np.diag(matrix)
    support = matrix.sum(axis=1).to_numpy()
    predicted = matrix.sum(axis=0).to_numpy()
    precision = np.divide(tp, predicted, out=np.zeros(len(labels)), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros(len(labels)), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(len(labels)), where=(precision + recall) != 0)
    return pd.DataFrame({"class": labels, "support": support, "predicted": predicted,
                         "precision": precision, "recall": recall, "f1": f1})


def margin_curve(data: pd.DataFrame) -> pd.DataFrame:
    """Return accuracy and retained coverage for each distinct similarity-margin threshold.

    Parameters
    ----------
    data : DataFrame
        Per-clip correctness and the difference between the two largest cosine
        scores.

    Returns
    -------
    DataFrame
        Threshold, retained fraction and accuracy, keeping equal margins
        together.
    """
    ranked = data.sort_values("margin", ascending=False)
    # Include complete groups of tied margins, rather than arbitrary tie breaks.
    ends = np.flatnonzero(~ranked.margin.duplicated(keep="last").to_numpy())
    return pd.DataFrame({"coverage": (ends + 1) / len(ranked),
                         "accuracy": ranked.correct.cumsum().to_numpy()[ends] / (ends + 1),
                         "threshold": ranked.margin.to_numpy()[ends]})
