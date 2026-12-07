import json
import os

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.preprocessing import label_binarize


def classification_metrics(labels, probs, class_names):
    """Accuracy, macro F1, macro one-vs-rest ROC AUC and PR AUC, plus per-class F1."""
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    preds = probs.argmax(axis=1)
    onehot = label_binarize(labels, classes=list(range(len(class_names))))
    per_class_f1 = f1_score(labels, preds, average=None, labels=list(range(len(class_names))),
                            zero_division=0)
    return {
        'accuracy': float(accuracy_score(labels, preds)),
        'macro_f1': float(f1_score(labels, preds, average='macro', zero_division=0)),
        'roc_auc': float(roc_auc_score(onehot, probs, average='macro')),
        'pr_auc': float(average_precision_score(onehot, probs, average='macro')),
        'per_class_f1': {c: float(f) for c, f in zip(class_names, per_class_f1)},
        'confusion_matrix': confusion_matrix(labels, preds,
                                             labels=list(range(len(class_names)))).tolist(),
    }


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)
