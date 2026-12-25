"""Find visually similar images across the three CrowdHuman splits."""
import argparse
import csv
from itertools import combinations
from math import log
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.common import dump, image_path, sha


def signature(path):
    with Image.open(path) as image:
        aspect = log(image.width / image.height)
        pixels = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    coefficients = cv2.dct(pixels)[:8, :8].ravel()
    encoded = np.packbits(coefficients > np.median(coefficients[1:])).tobytes()
    return int.from_bytes(encoded, "big"), aspect


def audit(root, distance, aspect_tolerance):
    with (root / "manifests/subset.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    signatures = {split: [] for split in ("train", "val", "test")}
    for row in rows:
        path = image_path(root, row["relative_path"])
        if sha(path) != row["sha256"]:
            raise ValueError(f"Image changed: {path}")
        fingerprint, aspect = signature(path)
        signatures[row["split"]].append((fingerprint, aspect, row))
    pairs = []
    for split_a, split_b in combinations(signatures, 2):
        for hash_a, aspect_a, a in signatures[split_a]:
            for hash_b, aspect_b, b in signatures[split_b]:
                difference = (hash_a ^ hash_b).bit_count()
                if difference <= distance and abs(aspect_a-aspect_b) <= aspect_tolerance:
                    pairs.append({"distance": difference, "left": a, "right": b})
    return sorted(pairs, key=lambda pair: (pair["distance"], pair["left"]["ID"], pair["right"]["ID"]))


def contact_sheets(root, output, pairs):
    for sheet_index, start in enumerate(range(0, len(pairs), 3), 1):
        group = pairs[start:start+3]
        canvas = Image.new("RGB", (880, 315 * len(group)), "white")
        draw = ImageDraw.Draw(canvas)
        for position, pair in enumerate(group):
            for column, side in enumerate(("left", "right")):
                row = pair[side]
                with Image.open(image_path(root, row["relative_path"])) as source:
                    image = source.convert("RGB")
                image.thumbnail((420, 270))
                x, y = 440*column, 315*position
                canvas.paste(image, (x+10, y+5))
                draw.text((x+10, y+283), f"{row['split']} {row['ID']} / {pair['distance']}", fill="black")
        canvas.save(output / f"perceptual-candidates-{sheet_index:02}.jpg", quality=90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--distance", type=int, default=4)
    parser.add_argument("--aspect-tolerance", type=float, default=.08)
    args = parser.parse_args()
    pairs = audit(args.root, args.distance, args.aspect_tolerance)
    dump(args.output / "perceptual-candidates.json", pairs)
    contact_sheets(args.root, args.output, pairs)
    print(f"Cross-split visual matches for review: {len(pairs)}")
