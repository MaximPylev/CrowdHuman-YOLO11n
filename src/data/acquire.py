"""Stage the shuffled candidate prefixes using one verified archive at a time."""
import argparse
import json
import random
import shutil
import subprocess
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from src.common import IMAGE_TYPES, dump, sha
from src.data.parse_odgt import parse
from src.data.prepare import prepare


def verified_file(raw, entry):
    name = entry["name"]
    target = raw / name
    if not target.is_file():
        partial = raw / (name + ".part")
        current = partial.stat().st_size if partial.exists() else 0
        if entry["bytes"] - current + 256 * 1024**2 > shutil.disk_usage(raw).free:
            raise OSError(f"Insufficient disk space for {name}")
        if current != entry["bytes"]:
            subprocess.run(["curl.exe", "--fail", "--location", "--silent", "--show-error",
                            "--retry", "2", "--connect-timeout", "25", "--continue-at", "-",
                            "--output", str(partial), entry["url"]], check=True)
        if partial.stat().st_size != entry["bytes"] or sha(partial) != entry["sha256"]:
            raise ValueError(f"Hash or size mismatch: {partial}")
        partial.replace(target)
    elif target.stat().st_size != entry["bytes"] or sha(target) != entry["sha256"]:
        raise ValueError(f"Hash or size mismatch: {target}")
    return target


def stage_archive(file, folder, ids):
    folder.mkdir(parents=True, exist_ok=True)
    total = 0
    with ZipFile(file) as archive:
        for record in archive.infolist():
            member = PurePosixPath(record.filename.replace(chr(92), "/"))
            if member.is_absolute() or ".." in member.parts or any(":" in p for p in member.parts):
                raise ValueError(f"Unsafe archive member: {record.filename}")
            if member.stem in ids and member.suffix.lower() in IMAGE_TYPES:
                destination = folder / member.name
                payload = archive.read(record)
                if destination.exists():
                    existing = destination.read_bytes()
                    if existing == payload:
                        total += 1
                        continue
                    if not payload.startswith(existing):
                        raise ValueError(f"Conflicting duplicate archive member: {member.name}")
                temporary = destination.with_suffix(".partial")
                temporary.write_bytes(payload)
                temporary.replace(destination)
                total += 1
    return total


def acquire(raw, output, train_limit, val_limit, exclusions):
    raw.mkdir(parents=True, exist_ok=True)
    entries = json.loads(Path("configs/author-sources.json").read_text(encoding="utf-8"))
    rng = random.Random(42)
    prefixes = {}
    for entry, split, limit in zip(entries[-2:], ("train", "val"), (train_limit, val_limit), strict=True):
        ids = sorted(parse(verified_file(raw, entry)))
        rng.shuffle(ids)
        prefixes[split] = set(ids[:limit])
    provenance = {"revision": "d97203da87e348ea69f7a7633a57c21a956120a6",
                  "train_prefix": train_limit, "val_prefix": val_limit, "archives": {}}
    for entry in entries[:4]:
        name = entry["name"]
        print(f"Processing {name}", flush=True)
        folder = raw / "candidates" / name
        marker = folder / "complete.json"
        expected = {"sha256": entry["sha256"], "bytes": entry["bytes"],
                    "prefix": val_limit if "_val" in name else train_limit}
        if marker.is_file():
            observed = json.loads(marker.read_text(encoding="utf-8"))
            if any(observed[key] != value for key, value in expected.items()):
                raise ValueError(f"Staging configuration changed for {name}; use a fresh staging directory")
        else:
            existed_before = (raw / name).is_file()
            archive = verified_file(raw, entry)
            count = stage_archive(archive, folder, prefixes["val" if "_val" in name else "train"])
            observed = dict(expected, candidates=count)
            dump(marker, observed)
            if not existed_before:
                archive.unlink()
        provenance["archives"][name] = observed
        print(f"{name}: {observed['candidates']} candidates verified", flush=True)
    dump(raw / "source-provenance.json", provenance)
    rows = prepare(raw, output, hardlink=True, exclusions=exclusions)
    manifests = output / "manifests"
    dump(manifests / "source-provenance.json", provenance)
    selection = manifests / "provenance.json"
    selection_info = json.loads(selection.read_text(encoding="utf-8"))
    selection_info["source_archive_bytes"] = {
        name: archive["bytes"] for name, archive in provenance["archives"].items()
    }
    dump(selection, selection_info)
    print(f"Validated {len(rows)} images", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accept-terms", action="store_true", required=True)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/subset"))
    parser.add_argument("--train-prefix", type=int, default=4450)
    parser.add_argument("--val-prefix", type=int, default=1150)
    parser.add_argument("--exclusions", type=Path, default=Path("configs/excluded-images.json"))
    args = parser.parse_args()
    exclusions = json.loads(args.exclusions.read_text(encoding="utf-8"))
    acquire(args.raw, args.output, args.train_prefix, args.val_prefix, exclusions)
