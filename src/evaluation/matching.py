"""Greedy matching for the local clipped-box protocol."""
import numpy as np


def overlaps(predictions, targets, coverage=False):
    a = np.asarray(predictions, dtype=float).reshape(-1, 4)
    b = np.asarray(targets, dtype=float).reshape(-1, 4)
    intersections = np.prod(np.maximum(
        np.minimum(a[:, None, 2:], b[None, :, 2:]) -
        np.maximum(a[:, None, :2], b[None, :, :2]), 0), axis=-1)
    pred_area = np.prod(a[:, 2:] - a[:, :2], axis=-1)[:, None]
    union = pred_area if coverage else pred_area + np.prod(b[:, 2:] - b[:, :2], axis=-1) - intersections
    return np.divide(intersections, union, out=np.zeros_like(intersections), where=union > 0)


def prepare_matches(detections, objects):
    ordered = sorted(detections, key=lambda det: -det["score"])
    valid = [obj for obj in objects if obj["bbox"] and not obj["ignore"]]
    ignore = [obj["bbox"] for obj in objects if obj["bbox"] and obj["ignore"]]
    pred = [det["bbox_xyxy"] for det in ordered]
    return (ordered, valid, overlaps(pred, [obj["bbox"] for obj in valid]),
            overlaps(pred, ignore, coverage=True))


def match(prepared, threshold, ignore_threshold=.5):
    ordered, gt, ious, ignored = prepared
    available = np.ones(len(gt), dtype=bool)
    results = []
    for i, detection in enumerate(ordered):
        if len(gt):
            eligible = np.where(available, ious[i], -1)
            best = int(eligible.argmax())
            if eligible[best] >= threshold:
                available[best] = False
                results.append((detection["score"], "TP", best, float(eligible[best])))
                continue
        overlap = float(ious[i].max()) if len(gt) else 0.0
        if np.any(ignored[i] >= ignore_threshold):
            status = "ignore"
        elif overlap >= threshold:
            status = "duplicate"
        elif overlap > .1:
            status = "localization"
        else:
            status = "background"
        results.append((detection["score"], status, None, overlap))
    return results
