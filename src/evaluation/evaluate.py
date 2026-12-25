"""Local ignore-aware evaluation and provenance checks."""
import argparse
import csv
import io
import json
import subprocess
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from src.common import dataset_fingerprint, dump, jsonl, write, write_jsonl
from src.evaluation.matching import match, prepare_matches
from src.evaluation.metrics import average_precision, precision_recall, summarize, visibility_group
from src.infer import add_options, detector_for, infer, inputs, settings_for

PROTOCOL = "clipped fbox; greedy IoU; ignore IoP >= 0.5; 101-point interpolated AP v1"


def calculate(rows, predictions, threshold, max_det):
    by_id = {row["ID"]: row for row in predictions}
    if not rows or len(by_id) != len(predictions) or set(by_id) != {row["ID"] for row in rows}:
        raise ValueError("Prediction IDs do not agree with canonical manifest")
    frames = {}
    for row in sorted(rows, key=lambda row: row["ID"]):
        pred = by_id[row["ID"]]
        if (row["width"], row["height"]) != (pred["width"], pred["height"]):
            raise ValueError(f"Image dimensions differ for {row['ID']}")
        frames[row["ID"]] = prepare_matches(pred["detections"], row["objects"])
    total = sum(len(frame[1]) for frame in frames.values())
    ap, pr = {}, []
    working = {}
    for iou in range(50, 100, 5):
        matches = {image_id: match(frame, iou/100) for image_id, frame in frames.items()}
        ranked = sorted((entry for entries in matches.values() for entry in entries if entry[1] != "ignore"),
                        key=lambda entry: -entry[0])
        statuses = [entry[1] for entry in ranked]
        ap[str(iou)] = average_precision(statuses, total)
        if iou == 50:
            p, r = precision_recall(statuses, total)
            pr = [dict(precision=float(pv), recall=float(rv)) for pv, rv in zip(p, r)]
            working = {image_id: [entry for entry in entries if entry[0] >= threshold]
                       for image_id, entries in matches.items()}
    groups = {axis: {} for axis in ("visibility", "height_px", "density", "truncation")}
    errors, sample_ious, count_errors = [], [], []
    overall = Counter()
    for image_id, entries in working.items():
        gt = frames[image_id][1]
        hits = {entry[2] for entry in entries if entry[1] == "TP"}
        statuses = Counter(entry[1] for entry in entries)
        overall.update(statuses)
        deviation = len(entries) - statuses["ignore"] - len(gt)
        count_errors.append(deviation)
        density = "0-9" if len(gt) < 10 else "10-29" if len(gt) < 30 else "30+"
        categories = set()
        for index, obj in enumerate(gt):
            height = obj["bbox"][3]-obj["bbox"][1]
            group = "0-31" if height < 32 else "32-95" if height < 96 else "96+"
            for axis, key in (("visibility", visibility_group(obj["visibility"])), ("height_px", group),
                              ("density", density), ("truncation", str(obj["truncated"]))):
                cell = groups[axis].setdefault(key, {"gt": 0, "tp": 0})
                cell["gt"] += 1
                cell["tp"] += index in hits
                if index not in hits and key in ("[0,.2)", "[.2,.5)", "0-31", "30+", "True"):
                    categories.add(f"{axis} {key}")
        sample_ious.extend(entry[3] for entry in entries if entry[1] == "TP")
        errors.append(dict(ID=image_id, gt=len(gt), miss=len(gt)-len(hits), count_delta=deviation,
                           categories=sorted(categories), **dict(statuses)))
    for axis in groups.values():
        for cell in axis.values():
            cell.update(fn=cell["gt"]-cell["tp"], recall=cell["tp"]/cell["gt"])
    latencies = [row["latency_ms"] for row in predictions]
    fp = sum(overall[key] for key in ("duplicate", "localization", "background"))
    summary = dict(
        ap50=ap["50"], ap75=ap["75"], map50_95=float(np.mean(list(ap.values()))) if total else None,
        ap=ap, confidence=threshold, total_gt=total, n_images=len(rows),
        count_mae=float(np.mean(np.abs(count_errors))), count_bias=float(np.mean(count_errors)),
        latency_median_ms=float(np.median(latencies)), latency_p95_ms=float(np.quantile(latencies, .95)),
        images_per_second=1000/float(np.mean(latencies)) if sum(latencies) else None,
        capped_images=sum(len(row["detections"]) >= max_det for row in predictions),
        groups=groups, **summarize(overall["TP"], fp, total),
    )
    return summary, errors, pr, sample_ious


def plot(output, metrics, errors, pr, ious):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    axes[0, 0].plot([p["recall"] for p in pr], [p["precision"] for p in pr])
    axes[0, 0].set(xlabel="Recall", ylabel="Precision", title="PR at IoU 0.50", xlim=(0, 1), ylim=(0, 1))
    for ax, axis in zip((axes[0, 1], axes[0, 2], axes[1, 0]), ("visibility", "density", "height_px")):
        group = metrics["groups"][axis]
        keys = sorted(group)
        ax.bar([f"{key}\n(n={group[key]['gt']})" for key in keys], [group[key]["recall"] for key in keys])
        ax.set(title=axis, ylabel="Recall", ylim=(0, 1))
    axes[1, 1].hist(ious, bins=20, range=(.5, 1))
    axes[1, 1].set_title("True-positive IoU")
    axes[1, 2].hist([row["count_delta"] for row in errors], bins=25)
    axes[1, 2].set_title("People count error")
    fig.savefig(output / "evaluation.png", dpi=150)
    plt.close(fig)


def evaluate(args):
    started = perf_counter()
    fingerprint = dataset_fingerprint(args.root)
    settings = settings_for(args)
    fixed = dict(settings=settings, dataset=fingerprint, threshold=args.threshold, protocol=PROTOCOL)
    lock = args.lock
    if args.split == "test":
        if not lock or not lock.is_file() or json.loads(lock.read_text(encoding="utf-8")) != fixed:
            raise ValueError("Test requires a matching configuration fixed on validation")
    if args.split == "val" and lock and lock.exists():
        if json.loads(lock.read_text(encoding="utf-8")) != fixed:
            raise ValueError(f"Configuration already fixed: {lock}")
    if not 0 <= args.conf <= args.threshold <= 1:
        raise ValueError("Expected 0 <= export confidence <= working threshold <= 1")
    metrics_path = args.output / "metrics.json"
    artifacts = ("errors_by_image.jsonl", "pr50.jsonl", "predictions.jsonl", "metrics.csv", "evaluation.png")
    if metrics_path.is_file():
        existing = json.loads(metrics_path.read_text(encoding="utf-8"))
        if existing["split"] != args.split or any(existing[key] != value for key, value in fixed.items()):
            raise ValueError(f"Existing metrics use different inputs or settings: {metrics_path}")
        if all((args.output / name).is_file() for name in artifacts):
            if args.split == "val" and lock and not lock.exists():
                dump(lock, fixed)
            print({key: existing[key] for key in ("ap50", "ap75", "map50_95", "recall")})
            return
    rows = [row for row in jsonl(args.root / "manifests/canonical.jsonl") if row["split"] == args.split]
    predictions = infer(inputs(args.root / "manifests/subset.csv", args.root, args.split),
                        args.output, settings, lambda: detector_for(args))
    metrics, errors, pr, ious = calculate(rows, predictions, args.threshold, args.max_det)
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    if result.returncode and Path("runs/project.git/HEAD").is_file():
        result = subprocess.run(["git", "--git-dir=runs/project.git", "rev-parse", "HEAD"],
                                capture_output=True, text=True)
    metrics.update(fixed, split=args.split, seconds=perf_counter()-started,
                   commit=result.stdout.strip() if result.returncode == 0 else None)
    write_jsonl(args.output / "errors_by_image.jsonl", errors)
    write_jsonl(args.output / "pr50.jsonl", pr)
    stream = io.StringIO()
    fields = ["ap50", "ap75", "map50_95", "precision", "recall", "f1", "count_mae", "count_bias", "n_images"]
    writer = csv.DictWriter(stream, fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerow(metrics)
    write(args.output / "metrics.csv", stream.getvalue())
    plot(args.output, metrics, errors, pr, ious)
    dump(metrics_path, metrics)
    if args.split == "val" and lock:
        dump(lock, fixed)
    print({key: metrics[key] for key in fields})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--root", type=Path, default=Path("data/subset"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--threshold", type=float, default=.25)
    parser.add_argument("--lock", type=Path)
    evaluate(parser.parse_args())
