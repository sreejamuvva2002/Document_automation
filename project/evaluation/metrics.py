from __future__ import annotations

from dataclasses import dataclass

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


@dataclass(slots=True)
class EvaluationMetrics:
    precision: float
    recall: float
    f1: float
    accuracy: float
    confusion_matrix: list[list[int]]


def compute_metrics(y_true: list[bool], y_pred: list[bool]) -> EvaluationMetrics:
    if not y_true:
        return EvaluationMetrics(
            precision=0.0,
            recall=0.0,
            f1=0.0,
            accuracy=0.0,
            confusion_matrix=[[0, 0], [0, 0]],
        )

    yt = [1 if x else 0 for x in y_true]
    yp = [1 if x else 0 for x in y_pred]

    return EvaluationMetrics(
        precision=float(precision_score(yt, yp, zero_division=0)),
        recall=float(recall_score(yt, yp, zero_division=0)),
        f1=float(f1_score(yt, yp, zero_division=0)),
        accuracy=float(accuracy_score(yt, yp)),
        confusion_matrix=confusion_matrix(yt, yp, labels=[0, 1]).tolist(),
    )
