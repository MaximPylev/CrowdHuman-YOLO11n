"""Build and validate a deterministic CrowdHuman dataset from ZIPs or folders."""
import argparse
import csv
import hashlib
import io
import json
import os
import random
import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import yaml
from PIL import Image, ImageDraw

from src.common import IMAGE_TYPES, dump, image_path, jsonl, normalize, sha, write, write_jsonl
from src.data.parse_odgt import canonical, parse

COUNTS = {"train": 4000, "val": 500, "test": 500}
FIELDS = ["ID", "split", "source_split", "relative_path", "width", "height",
          "sha256", "person_count", "ignored_count"]


def index_images(raw, stack):
    candidates = {}
    for path in sorted(raw.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_TYPES:
            candidates.setdefault(path.stem, []).append((path.read_bytes, path.suffix.lower(), path))
        if path.is_file() and path.name.lower().startswith("crowdhuman_") and path.suffix == ".zip":
            if path.name.lower() == "crowdhuman_test.zip":
                continue
            archive = stack.enter_context(ZipFile(path))
            for info in archive.infolist():
                member = PurePosixPath(info.filename.replace(chr(92), "/"))
                if member.is_absolute() or ".." in member.parts or any(":" in p for p in member.parts):
                    raise ValueError(f"Unsafe archive member: {info.filename}")
                if not info.is_dir() and member.suffix.lower() in IMAGE_TYPES:
                    candidates.setdefault(member.stem, []).append(
                        (lambda archive=archive, info=info: archive.read(info), member.suffix.lower(), None)
                    )
    return candidates


def labels(objects, width, height):
    return "".join("0 " + " ".join(f"{value:.10f}" for value in normalize(obj["bbox"], width, height)) + "\n"
                   for obj in objects if obj["bbox"] and not obj["ignore"])


def select(source, destination_names, annotations, candidates, root, rng, seen_ids, seen_images, rejected,
           hardlink, exclusions):
    ordered = sorted(annotations)
    rng.shuffle(ordered)
    expected = sum(count for _, count in destination_names)
    assignments = iter(split for split, count in destination_names for _ in range(count))
    count = 0
    for image_id in ordered:
        if count == expected:
            break
        if image_id in exclusions:
            rejected.append({"ID": image_id, "source": source, **exclusions[image_id]})
            continue
        if image_id in seen_ids:
            rejected.append({"ID": image_id, "source": source, "reason": "repeated ID"})
            continue
        found = candidates.get(image_id, [])
        try:
            if not found:
                raise ValueError("missing image")
            payload, extension = found[0][0](), found[0][1]
            if any(read() != payload for read, _, _ in found[1:]):
                raise ValueError("ambiguous image ID")
            with Image.open(io.BytesIO(payload)) as image:
                rgb = image.convert("RGB")
                width, height = rgb.size
                pixel_hash = hashlib.sha256(f"{width}x{height}:".encode() + rgb.tobytes()).hexdigest()
            digest = hashlib.sha256(payload).hexdigest()
            if pixel_hash in seen_images or digest in seen_images:
                raise ValueError("duplicate image")
        except (ValueError, OSError, BadZipFile, Image.DecompressionBombError) as error:
            rejected.append({"ID": image_id, "source": source, "reason": str(error)})
            continue
        split = next(assignments)
        objects = [canonical(box, width, height) for box in annotations[image_id]]
        relative = f"images/{split}/{image_id}{extension}"
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if hardlink and found[0][2] is not None:
            os.link(found[0][2], target)
        else:
            target.write_bytes(payload)
        write(root / "labels" / split / f"{image_id}.txt", labels(objects, width, height))
        seen_ids.add(image_id)
        seen_images.update((digest, pixel_hash))
        count += 1
        yield dict(ID=image_id, split=split, source_split=source, relative_path=relative,
                   width=width, height=height, sha256=digest,
                   person_count=sum(bool(obj["bbox"]) and not obj["ignore"] for obj in objects),
                   ignored_count=sum(obj["ignore"] for obj in objects), objects=objects)
    if count != expected:
        raise ValueError(f"{source}: {count} readable unique images, need {expected}")


def validate(root, counts=COUNTS):
    rows = jsonl(root / "manifests/canonical.jsonl")
    if Counter(row["split"] for row in rows) != Counter(counts):
        raise ValueError("Invalid split counts")
    for key in ("ID", "sha256", "relative_path"):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate {key}")
    with (root / "manifests/subset.csv").open(newline="", encoding="utf-8") as stream:
        manifest = list(csv.DictReader(stream))
    if manifest != [{key: str(row[key]) for key in FIELDS} for row in rows]:
        raise ValueError("CSV and canonical manifest disagree")
    for row in rows:
        path = image_path(root, row["relative_path"])
        if row["source_split"] != ("train" if row["split"] == "train" else "val"):
            raise ValueError(f"Invalid source split: {row['ID']}")
        with Image.open(path) as image:
            image.load()
            if image.size != (row["width"], row["height"]) or sha(path) != row["sha256"]:
                raise ValueError(f"Image changed: {path}")
        actual = (root / "labels" / row["split"] / (path.stem + ".txt")).read_text(encoding="utf-8")
        if actual != labels(row["objects"], row["width"], row["height"]):
            raise ValueError(f"Invalid label file: {path}")
        for line in actual.splitlines():
            _, *values = line.split()
            x, y, w, h = map(float, values)
            if w <= 0 or h <= 0 or min(x-w/2, y-h/2, 1-x-w/2, 1-y-h/2) < -1e-9:
                raise ValueError(f"Box out of range: {path}")
    return rows


def statistics(root, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stats = {}
    for split in sorted({row["split"] for row in rows}):
        images = [row for row in rows if row["split"] == split]
        objects = [obj for row in images for obj in row["objects"]]
        valid = [obj for obj in objects if obj["bbox"] and not obj["ignore"]]
        stats[split] = {
            "images": len(images), "people": len(valid),
            "ignore": sum(obj["ignore"] for obj in objects),
            "ignore_fraction": sum(obj["ignore"] for obj in objects)/len(objects) if objects else None,
            "invalid_fbox": sum(not obj["bbox"] for obj in objects),
            "clipped_fbox": sum(obj["truncated"] for obj in objects),
            "missing_visibility": sum(obj["visibility"] is None for obj in valid),
            "max_people": max(row["person_count"] for row in images),
        }
        fig, axes = plt.subplots(2, 2, layout="constrained")
        axes[0, 0].hist([row["person_count"] for row in images], bins=25)
        axes[0, 0].set_title("People per frame")
        axes[0, 1].hist([obj["bbox"][3]-obj["bbox"][1] for obj in valid], bins=25)
        axes[0, 1].set_title("Full-body box height (px)")
        axes[1, 0].hist([obj["visibility"] for obj in valid if obj["visibility"] is not None], bins=20)
        axes[1, 0].set_title("Visible/full clipped area")
        axes[1, 1].scatter([row["width"] for row in images], [row["height"] for row in images], s=3)
        axes[1, 1].set_title("Image width and height (px)")
        fig.savefig(root / "manifests" / f"statistics-{split}.png", dpi=150)
        plt.close(fig)
    dump(root / "manifests/statistics.json", stats)


def previews(root, rows):
    def priorities(row):
        return (
            row["person_count"],
            sum(obj["truncated"] for obj in row["objects"]),
            sum(obj["visibility"] is not None and obj["visibility"] < .2 for obj in row["objects"]),
        )

    selected = {}
    for index in range(3):
        for row in sorted(rows, key=lambda row: (-priorities(row)[index], row["ID"]))[:8]:
            selected[row["ID"]] = row
    for row in sorted(rows, key=lambda row: row["sha256"]):
        if len(selected) >= 24:
            break
        selected.setdefault(row["ID"], row)
    folder = root / "manifests/annotation-previews"
    folder.mkdir(exist_ok=True)
    for row in selected.values():
        with Image.open(root / row["relative_path"]) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        for obj in row["objects"]:
            if obj["bbox"]:
                draw.rectangle(obj["bbox"], outline="orange" if obj["ignore"] else "cyan", width=2)
            if obj["visible_bbox"] and not obj["ignore"]:
                draw.rectangle(obj["visible_bbox"], outline="lime", width=1)
        image.thumbnail((1280, 1280))
        image.save(folder / (row["ID"] + ".jpg"))


def prepare(raw, output, counts=COUNTS, seed=42, hardlink=False, exclusions=None):
    raw, output = raw.resolve(), output.resolve()
    exclusions = exclusions or {}
    if output.exists():
        provenance = json.loads((output / "manifests/provenance.json").read_text(encoding="utf-8"))
        if exclusions != provenance.get("reviewed_exclusions", {}):
            raise ValueError(f"{output}: exclusions changed; prepare a new output directory")
        return validate(output, counts)
    sources = {}
    for split in ("train", "val"):
        matches = list(raw.rglob(f"annotation_{split}.odgt"))
        if len(matches) != 1:
            raise ValueError(f"{raw}: expected one annotation_{split}.odgt, found {len(matches)}")
        sources[split] = matches[0]
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        stage = output.parent / f".prepare-{uuid4().hex}"
        stage.mkdir()
        stack.callback(shutil.rmtree, stage)
        root = stage / "dataset"
        candidates = index_images(raw, stack)
        rng = random.Random(seed)
        seen_ids, seen_images, rejected, rows = set(), set(), [], []
        for source, splits in (("train", ("train",)), ("val", ("val", "test"))):
            rows.extend(select(source, [(split, counts[split]) for split in splits],
                               parse(sources[source]), candidates, root, rng, seen_ids, seen_images, rejected,
                               hardlink, exclusions))
        manifests = root / "manifests"
        write_jsonl(manifests / "canonical.jsonl", rows)
        with (manifests / "subset.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        write_jsonl(manifests / "rejections.jsonl", rejected)
        dump(manifests / "provenance.json", {"seed": seed, "counts": counts, "annotation_sha256": {
            split: sha(path) for split, path in sources.items()
        }, "subset_sha256": sha(manifests / "subset.csv"),
            "reviewed_exclusions": exclusions,
            "source_archive_bytes": {p.name: p.stat().st_size for p in raw.rglob("CrowdHuman_*.zip") if p.is_file()},
            "selected_image_bytes": sum((root / row["relative_path"]).stat().st_size for row in rows),
            "free_bytes_before_publish": shutil.disk_usage(output.parent).free})
        write(root / "dataset.yaml", yaml.safe_dump(
            {"train": "images/train", "val": "images/val", "test": "images/test", "names": {0: "person"}}))
        validate(root, counts)
        statistics(root, rows)
        previews(root, rows)
        root.rename(output)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/subset"))
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--exclusions", type=Path, default=Path("configs/excluded-images.json"))
    args = parser.parse_args()
    if not args.validate and args.raw is None:
        parser.error("--raw is required for preparation")
    if args.validate:
        rows = validate(args.output)
    else:
        exclusions = json.loads(args.exclusions.read_text(encoding="utf-8"))
        rows = prepare(args.raw, args.output, exclusions=exclusions)
    print(dict(Counter(row["split"] for row in rows)))
