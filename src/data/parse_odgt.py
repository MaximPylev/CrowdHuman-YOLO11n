import re

from src.common import area, clip, xyxy, jsonl


def parse(path):
    records = {}
    for row in jsonl(path):
        image_id = row["ID"]
        if not isinstance(image_id, str) or image_id in (".", "..") or not re.fullmatch(r"[a-zA-Z0-9_,.-]+", image_id):
            raise ValueError(f"Invalid CrowdHuman ID: {image_id!r}")
        if image_id in records:
            raise ValueError(f"Repeated ID in {path}: {image_id}")
        if not isinstance(row["gtboxes"], list):
            raise ValueError(f"Invalid gtboxes: {image_id}")
        records[image_id] = row["gtboxes"]
    return records


def clipped_box(values, width, height):
    try:
        return clip(xyxy(values), width, height)
    except (TypeError, ValueError):
        return None


def canonical(box, width, height):
    full = clipped_box(box.get("fbox"), width, height)
    visible = clipped_box(box.get("vbox"), width, height)
    ignored = box.get("tag") != "person" or bool((box.get("extra") or {}).get("ignore", 0))
    visibility = None
    if full and visible and area(visible) <= area(full):
        visibility = area(visible) / area(full)
    return {
        "original": box, "bbox": full, "visible_bbox": visible, "ignore": ignored,
        "visibility": visibility, "truncated": bool(full and tuple(full) != xyxy(box["fbox"])),
    }
