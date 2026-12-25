import numpy as np


def precision_recall(statuses, total):
    tp = np.cumsum([status == "TP" for status in statuses])
    return tp / np.arange(1, len(tp)+1), tp / total if total else np.zeros(len(tp))


def average_precision(statuses, total):
    if not total:
        return None
    precision, recall = precision_recall(statuses, total)
    envelope = np.maximum.accumulate(np.r_[precision, 0][::-1])[::-1]
    return float(envelope[np.searchsorted(recall, np.linspace(0, 1, 101))].mean())


def summarize(tp, fp, total):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / total if total else None
    f1 = 2 * precision * recall / (precision + recall) if recall is not None and precision + recall else 0.0
    return dict(tp=tp, fp=fp, fn=total-tp, precision=precision, recall=recall, f1=f1)


def visibility_group(value):
    if value is None:
        return "missing"
    if value < .2:
        return "[0,.2)"
    if value < .5:
        return "[.2,.5)"
    if value < .8:
        return "[.5,.8)"
    return "[.8,1]"
