"""Fine-tune a locally available YOLO checkpoint."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import yaml

from src.common import dataset_fingerprint, dump, jsonl, sha, write


def run(args):
    import torch
    from ultralytics import YOLO

    root, output = args.root.resolve(), args.output.resolve()
    model_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model = Path(model_cfg.pop("model")).resolve()
    if not model.is_file():
        raise FileNotFoundError(f"Local pretrained checkpoint required: {model}")
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch installation")
    if args.batch:
        model_cfg["batch"] = args.batch
    if args.device == "cpu" or args.no_amp:
        model_cfg["amp"] = False
    output.mkdir(parents=True, exist_ok=True)
    data = {"path": root.as_posix(), "names": {0: "person"}, "train": "images/train", "val": "images/val"}
    if args.smoke:
        rows = jsonl(root / "manifests/canonical.jsonl")
        for split, count in (("train", 24), ("val", 8)):
            listing = output / f"{split}.txt"
            chosen = [root / row["relative_path"] for row in rows if row["split"] == split][:count]
            write(listing, "".join(path.as_posix() + "\n" for path in chosen))
            data[split] = listing.as_posix()
        model_cfg.update(epochs=1, batch=min(model_cfg["batch"], 4),
                         close_mosaic=0, amp=False)
    yaml_path = output / "dataset.yaml"
    run_cfg = dict(dataset=dataset_fingerprint(root), pretrained_sha256=sha(model), device=args.device,
                   smoke=args.smoke, data=data, train=model_cfg)
    config_path = output / "effective.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != run_cfg:
        raise ValueError(f"Training configuration changed: {config_path}")
    dump(config_path, run_cfg)
    write(yaml_path, yaml.safe_dump(data))
    best = output / "train/weights/best.pt"
    last = output / "train/weights/last.pt"
    finished = output / "complete.json"
    if finished.is_file():
        if sha(best) != json.loads(finished.read_text(encoding="utf-8"))["best_sha256"]:
            raise ValueError(f"Best checkpoint changed: {best}")
        print(best)
        return
    if last.exists() and not args.resume:
        raise ValueError(f"Checkpoint exists: use --resume or use a new output directory ({last})")
    if args.resume and not last.is_file():
        raise FileNotFoundError(last)
    start = perf_counter()
    if args.resume:
        checkpoint = torch.load(last, map_location="cpu", weights_only=False)
        if checkpoint.get("epoch", -1) < 0 or checkpoint.get("optimizer") is None:
            raise ValueError(f"Checkpoint does not contain optimizer/epoch state: {last}")
        del checkpoint
        YOLO(str(last)).train(resume=True, device=args.device)
    else:
        YOLO(str(model)).train(data=str(yaml_path), device=args.device, project=str(output),
                              name="train", exist_ok=True, plots=True, **model_cfg)
    dump(finished, dict(best_sha256=sha(best), last_sha256=sha(last),
                        elapsed_seconds_this_invocation=perf_counter()-start))
    print(best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/subset"))
    parser.add_argument("--config", type=Path, default=Path("configs/yolo11n_640.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    run(parser.parse_args())
