"""Geometry and file formats shared by the pipeline."""
import hashlib
import json
import math
import os
from pathlib import Path

IMAGE_TYPES = {".jpg", ".jpeg", ".png"}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dataset_fingerprint(root):
    folder = root / "manifests"
    return {name: sha(folder / name) for name in ("canonical.jsonl", "subset.csv")}


def jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def dump(path, value):
    write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_jsonl(path, rows):
    write(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def clip(box, width, height):
    x1, y1, x2, y2 = box
    if not all(math.isfinite(v) for v in box):
        return None
    clipped = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    return clipped if clipped[2] > clipped[0] and clipped[3] > clipped[1] else None


def xyxy(box):
    x, y, w, h = box
    return x, y, x + w, y + h


def area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def intersection(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b):
    overlap = intersection(a, b)
    union = area(a) + area(b) - overlap
    return overlap / union if union else 0.0


def normalize(box, width, height):
    x1, y1, x2, y2 = box
    return (x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2-x1)/width, (y2-y1)/height


def image_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Image escapes data root: {relative}")
    return path

