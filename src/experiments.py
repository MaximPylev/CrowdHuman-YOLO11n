"""Freeze the validation choice and summarize completed experiments."""
import argparse
import csv
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw

from src.common import dump, image_path, jsonl, sha, write


def register(runs, out):
    fields = ("experiment", "status", "split", "commit", "dataset_sha256", "weights_sha256", "weights",
              "seed", "device", "imgsz", "ap50", "ap75", "map50_95", "precision", "recall", "f1",
              "evaluation_seconds", "training_seconds_this_invocation")
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fields, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    for model in ("E01", "E02"):
        for split in ("val", "test"):
            folder = runs / model
            file = folder / split / "metrics.json"
            row = {"experiment": model, "split": split, "status": "pending"}
            if file.is_file():
                values = json.loads(file.read_text(encoding="utf-8"))
                training = folder / "complete.json"
                row.update(values, status="complete", dataset_sha256=values["dataset"]["subset.csv"],
                           weights_sha256=values["settings"]["weights_sha256"],
                           device=values["settings"]["device"], imgsz=values["settings"]["imgsz"],
                           evaluation_seconds=values["seconds"],
                           weights="weights/yolo11n.pt" if model == "E01" else str(folder / "train/weights/best.pt"))
                if training.is_file():
                    row["seed"] = json.loads((folder / "effective.json").read_text(encoding="utf-8"))["train"]["seed"]
                    row["training_seconds_this_invocation"] = json.loads(training.read_text(encoding="utf-8"))[
                        "elapsed_seconds_this_invocation"]
            writer.writerow(row)
    write(out, stream.getvalue())


def comparison(runs, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings = [json.loads((runs / model / "test/metrics.json").read_text(encoding="utf-8"))
                for model in ("E01", "E02")]
    if settings[0]["dataset"] != settings[1]["dataset"]:
        raise ValueError("Cannot compare different evaluation datasets")
    folder = runs / "comparison"
    folder.mkdir(parents=True, exist_ok=True)
    names = ("ap50", "ap75", "map50_95", "recall")
    fig, axes = plt.subplots(1, 2, layout="constrained", figsize=(10, 4))
    x = list(range(len(names)))
    for i, metrics in enumerate(settings):
        axes[0].bar([position + (i-.5)*.35 for position in x], [metrics[key] for key in names],
                    .35, label=f"E0{i+1}")
    axes[0].set(xticks=x, xticklabels=names, ylim=(0, 1))
    axes[0].legend()
    axes[1].scatter([metrics["latency_median_ms"] for metrics in settings],
                    [metrics["ap50"] for metrics in settings])
    for i, metrics in enumerate(settings):
        axes[1].annotate(f"E0{i+1}", (metrics["latency_median_ms"], metrics["ap50"]))
    axes[1].set(xlabel="Median inference latency (ms/image)", ylabel="AP50", ylim=(0, 1))
    fig.savefig(folder / "comparison.png", dpi=150)
    plt.close(fig)
    baseline, trained = [
        {r["ID"]: r for r in jsonl(runs / model / "test/predictions.jsonl")} for model in ("E01", "E02")]
    annotations = {r["ID"]: r for r in jsonl(root / "manifests/canonical.jsonl") if r["split"] == "test"}
    errors = jsonl(runs / "E02/test/errors_by_image.jsonl")
    selected = {}
    for category in ("visibility [0,.2)", "visibility [.2,.5)", "height_px 0-31", "density 30+",
                     "truncation True", "background", "duplicate", "localization", "success"):
        candidates = [row for row in errors if category in row["categories"] or row.get(category, 0)
                      or (category == "success" and row.get("TP", 0) > 0 and not row["miss"])]
        for row in sorted(candidates, key=lambda row: row["ID"]):
            if row["ID"] not in selected:
                selected[row["ID"]] = category
                break
    for row in sorted(errors, key=lambda row: (-abs(row["count_delta"]), row["ID"])):
        if len(selected) >= 18:
            break
        selected.setdefault(row["ID"], "count error")
    for index, (image_id, category) in enumerate(selected.items(), 1):
        annotation = annotations[image_id]
        with Image.open(image_path(root, annotation["relative_path"])) as photo:
            original = photo.convert("RGB")
        panels = []
        for label, prediction, metrics in zip(("E01", "E02"), (baseline, trained), settings, strict=True):
            image = original.copy()
            draw = ImageDraw.Draw(image)
            for obj in annotation["objects"]:
                if obj["bbox"] and not obj["ignore"]:
                    draw.rectangle(obj["bbox"], outline="cyan", width=2)
            for det in prediction[image_id]["detections"]:
                if det["score"] >= metrics["confidence"]:
                    draw.rectangle(det["bbox_xyxy"], outline="lime", width=2)
            image.thumbnail((600, 650))
            panels.append((label, image))
        canvas = Image.new("RGB", (sum(image.width for _, image in panels), panels[0][1].height + 40), "#101010")
        x = 0
        for label, image in panels:
            ImageDraw.Draw(canvas).text((x+5, 5), f"{label} | {image_id} | {category}", fill="white")
            canvas.paste(image, (x, 35))
            x += image.width
        canvas.save(folder / f"{index:02}.jpg")
    dump(folder / "examples.json", selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "compare", "register"))
    parser.add_argument("--choice", choices=("E01", "E02"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--root", type=Path, default=Path("data/subset"))
    args = parser.parse_args()
    choice_file = args.runs / "final-selection.json"
    if args.action == "select":
        validation = {model: args.runs / model / "val/metrics.json" for model in ("E01", "E02")}
        scores = {model: json.loads(file.read_text(encoding="utf-8"))["ap50"] for model, file in validation.items()}
        selected = max(scores, key=lambda model: (scores[model], model))
        if selected != args.choice:
            raise ValueError("Expected best val AP50, with E02 as tiebreaker")
        decision = {"selection": selected, "val_ap50": scores,
                    "metrics_sha256": {model: sha(file) for model, file in validation.items()}}
        if choice_file.exists():
            previous = json.loads(choice_file.read_text(encoding="utf-8"))
            if previous != decision:
                raise ValueError("Validation selection was already frozen")
        else:
            dump(choice_file, decision)
    elif args.action == "compare":
        comparison(args.runs, args.root)
    register(args.runs, Path("experiments/registry.csv"))


if __name__ == "__main__":
    main()
