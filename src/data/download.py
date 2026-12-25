"""Import verified-provider HTTPS file links supplied after accepting the terms."""
import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from src.common import sha

NAMES = {"annotation_train.odgt", "annotation_val.odgt", "CrowdHuman_val.zip",
         *(f"CrowdHuman_train0{i}.zip" for i in range(1, 4))}
PROVIDERS = {"drive.google.com", "drive.usercontent.google.com", "www.crowdhuman.org"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True, help="JSON with name, url, sha256 and optional bytes")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--accept-terms", action="store_true", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for entry in json.loads(args.sources.read_text(encoding="utf-8")):
        name, url, expected = (entry[key] for key in ("name", "url", "sha256"))
        parsed = urlparse(url)
        if name not in NAMES or parsed.scheme != "https" or parsed.hostname not in PROVIDERS:
            raise ValueError(f"Unsupported download: {name}")
        target = args.out / name
        if target.exists():
            if sha(target) != expected:
                raise ValueError(f"Existing file has a different hash: {target}")
            continue
        if entry.get("bytes", 0) > shutil.disk_usage(args.out).free:
            raise ValueError(f"Insufficient disk space for {name}")
        partial = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(url, timeout=60) as response:
            if "text/html" in response.headers.get("Content-Type", "").lower():
                raise ValueError(f"Provider returned an access page. Download {name} via the official page.")
            with partial.open("wb") as stream:
                shutil.copyfileobj(response, stream)
        if sha(partial) != expected:
            raise ValueError(f"Hash mismatch: {partial}")
        partial.replace(target)


if __name__ == "__main__":
    main()
