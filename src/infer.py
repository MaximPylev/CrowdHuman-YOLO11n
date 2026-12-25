"""Run person detection on an image, folder, or the generated subset CSV."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw
from tqdm import tqdm

from src.common import IMAGE_TYPES, dump, image_path, sha, write, write_jsonl
from src.models.yolo import YoloDetector


def inputs(source, root, split):
    if source.suffix.lower() == ".csv":
        with source.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        root = root or source.parent.parent
        return [(row["ID"], image_path(root, row["relative_path"]), row["sha256"])
                for row in rows if split == "all" or row["split"] == split]
    if split != "all":
        raise ValueError("A split requires a CSV manifest")
    paths = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_TYPES) if source.is_dir() else [source]
    return [((p.relative_to(source).as_posix() if source.is_dir() else p.name), p, sha(p)) for p in paths]


def preview(image, row, file):
    draw = ImageDraw.Draw(image)
    for det in row["detections"]:
        draw.rectangle(det["bbox_xyxy"], outline="lime", width=2)
    image.thumbnail((1280, 1280))
    image.save(file)


def infer(items, output, settings, factory, previews=0):
    items = list(items)
    if not items or len(items) != len({item[0] for item in items}):
        raise ValueError("Expected distinct nonempty inputs")
    fingerprints = {image_id: digest for image_id, _, digest in items}
    settings = {**settings, "input_sha256": hashlib.sha256(
        json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()}
    config = output / "configuration.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != settings:
        raise ValueError(f"Existing output belongs to different inputs or settings: {output}")
    dump(config, settings)
    records = output / "records"
    errors, predictions, pending = [], [], []
    for image_id, path, digest in items:
        key = hashlib.sha256(image_id.encode()).hexdigest()
        record = records / f"{key}.json"
        if record.exists():
            predictions.append(json.loads(record.read_text(encoding="utf-8")))
        else:
            pending.append((image_id, path, digest, record))
    detector = None
    batch = settings["batch"]
    if batch < 1:
        raise ValueError("batch must be positive")

    for start in tqdm(range(0, len(pending), batch), desc="Inference"):
        valid, images = [], []
        for image_id, path, digest, record in pending[start:start+batch]:
            try:
                payload = path.read_bytes()
                if hashlib.sha256(payload).hexdigest() != digest:
                    raise ValueError("input SHA-256 mismatch")
                with Image.open(io.BytesIO(payload)) as source:
                    images.append(source.convert("RGB"))
                valid.append((image_id, record))
            except (OSError, ValueError) as error:
                errors.append({"ID": image_id, "error": str(error)})
        if not valid:
            continue
        if detector is None:
            detector = factory()
            for _ in range(settings["warmup"]):
                detector.predict_batch(images)
        start_time = perf_counter()
        try:
            detected = detector.predict_batch(images)
        except Exception as error:
            errors.extend({"ID": image_id, "error": str(error)} for image_id, _ in valid)
            continue
        milliseconds = (perf_counter() - start_time) * 1000 / len(valid)
        for (image_id, record), image, detections in zip(valid, images, detected, strict=True):
            row = dict(ID=image_id, width=image.width, height=image.height, latency_ms=milliseconds,
                       detections=[dict(bbox_xyxy=list(det.bbox_xyxy), score=det.score, class_id=det.class_id)
                                   for det in detections])
            dump(record, row)
            predictions.append(row)
    predictions.sort(key=lambda row: row["ID"])
    write_jsonl(output / "predictions.jsonl", predictions)
    write_jsonl(output / "errors.jsonl", errors)
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["ID", "count", "latency_ms"])
    writer.writerows((row["ID"], len(row["detections"]), row["latency_ms"]) for row in predictions)
    write(output / "counts.csv", stream.getvalue())
    if previews:
        folder = output / "examples"
        folder.mkdir(exist_ok=True)
        paths = {image_id: path for image_id, path, _ in items}
        for index, row in enumerate(predictions[:previews]):
            with Image.open(paths[row["ID"]]) as image:
                preview(image.convert("RGB"), row, folder / f"{index:03d}.jpg")
    if errors:
        raise RuntimeError(f"{len(errors)} inference errors, see {output / 'errors.jsonl'}")
    return predictions


def add_options(parser):
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=.001)
    parser.add_argument("--iou", type=float, default=.65)
    parser.add_argument("--max-det", type=int, default=500)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--experiment", default="local")


def settings_for(args):
    return dict(weights_sha256=sha(args.weights), weights_bytes=args.weights.stat().st_size,
                device=args.device, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                max_det=args.max_det, batch=args.batch, warmup=args.warmup, experiment=args.experiment)


def detector_for(args):
    return YoloDetector(args.weights, args.device, args.imgsz, args.conf, args.iou, args.max_det)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--split", choices=("all", "train", "val", "test"), default="all")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previews", type=int, default=0)
    args = parser.parse_args()
    infer(inputs(args.source, args.root, args.split), args.output, settings_for(args),
          lambda: detector_for(args), args.previews)
