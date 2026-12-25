from zipfile import ZipFile

import pytest
from PIL import Image

from src.common import iou, normalize, sha, write_jsonl
from src.models.base import Detection

BOX = {"tag": "person", "fbox": [-5, 5, 25, 20], "vbox": [0, 5, 10, 20],
       "head_attr": {"ignore": 1}}


def test_geometry_and_ignore():
    from src.data.parse_odgt import canonical

    obj = canonical(BOX, 64, 64)
    assert obj["bbox"] == (0, 5, 20, 25)
    assert obj["visibility"] == .5
    assert not obj["ignore"]
    assert obj["truncated"]
    assert canonical({**BOX, "extra": {"ignore": 1}}, 64, 64)["ignore"]
    assert canonical({**BOX, "tag": "mask"}, 64, 64)["ignore"]
    assert canonical({**BOX, "fbox": [1, 1, 0, 10]}, 64, 64)["bbox"] is None
    assert canonical({**BOX, "vbox": None}, 64, 64)["visibility"] is None
    x, y, w, h = normalize(obj["bbox"], 64, 64)
    assert ((x-w/2)*64, (y-h/2)*64, (x+w/2)*64, (y+h/2)*64) == obj["bbox"]
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1/3)


@pytest.mark.parametrize(("value", "group"), [(0, "[0,.2)"), (.2, "[.2,.5)"), (.5, "[.5,.8)"),
                                               (.8, "[.8,1]"), (1, "[.8,1]"), (None, "missing")])
def test_visibility(value, group):
    from src.evaluation.metrics import visibility_group

    assert visibility_group(value) == group


def test_matches_and_ap():
    from src.evaluation.matching import match, prepare_matches
    from src.evaluation.metrics import average_precision

    objects = [{"bbox": [0, 5, 20, 25], "ignore": False},
               {"bbox": [30, 30, 50, 50], "ignore": True}]
    predictions = [
        {"bbox_xyxy": [31, 31, 34, 34], "score": .99},
        {"bbox_xyxy": [0, 5, 20, 25], "score": .9},
        {"bbox_xyxy": [0, 5, 20, 25], "score": .8},
    ]
    assert [row[1] for row in match(prepare_matches(predictions, objects), .5)] == ["ignore", "TP", "duplicate"]
    assert [row[1] for row in match(prepare_matches(predictions[:1], []), .5)] == ["background"]
    assert not match(prepare_matches([], objects), .5)
    assert average_precision(["FP", "TP"], 1) == .5
    assert average_precision(["TP", "FP"], 1) == 1
    assert average_precision([], 1) == 0
    assert average_precision([], 0) is None


def fixture_data(raw):
    raw.mkdir()
    for split, indices in (("train", [1, 2, 3]), ("val", [4, 5, 6, 7])):
        rows = []
        for i in indices:
            image_id = f"{i},image"
            color = 10 if i in (1, 4) else i * 30
            Image.new("RGB", (64, 64), (color, color, 0)).save(raw / f"{image_id}.png")
            rows.append({"ID": image_id, "gtboxes": [BOX]})
        write_jsonl(raw / f"annotation_{split}.odgt", rows)


class FixedDetector:
    def predict_batch(self, images):
        return [[Detection((0, 5, 20, 25), .99)] for _ in images]


def test_integration(tmp_path):
    from src.data.prepare import prepare, validate
    from src.evaluation.evaluate import calculate, plot
    from src.infer import infer, inputs

    raw = tmp_path / "source with spaces"
    fixture_data(raw)
    root = tmp_path / "subset"
    counts = dict(train=3, val=2, test=1)
    rows = prepare(raw, root, counts)
    assert len({row["sha256"] for row in rows}) == 6
    assert len({row["ID"] for row in rows}) == 6
    root_copy = tmp_path / "second subset"
    prepare(raw, root_copy, counts)
    manifest = root / "manifests/subset.csv"
    assert sha(manifest) == sha(root_copy / "manifests/subset.csv")
    assert rows[-1]["source_split"] == "val"
    assert len(validate(root, counts)) == 6
    out = tmp_path / "evaluation"
    config = dict(batch=2, warmup=1)
    items = inputs(manifest, root, "val")
    predicted = infer(items, out, config, FixedDetector)
    assert infer(items, out, config, lambda: pytest.fail("Existing results must be reused")) == predicted
    metrics, errors, pr, ious = calculate([row for row in rows if row["split"] == "val"], predicted, .25, 500)
    assert metrics["ap50"] == metrics["map50_95"] == metrics["recall"] == 1
    assert metrics["groups"]["visibility"]["[.5,.8)"]["tp"] == 2
    plot(out, metrics, errors, pr, ious)
    assert (out / "evaluation.png").stat().st_size


def test_unsafe_zip_and_ids(tmp_path):
    from src.data.parse_odgt import parse
    from src.data.prepare import prepare

    source = tmp_path / "source"
    fixture_data(source)
    with ZipFile(source / "CrowdHuman_train01.zip", "w") as archive:
        archive.writestr("../escaped.png", b"bad")
    with pytest.raises(ValueError, match="Unsafe archive"):
        prepare(source, tmp_path / "out", dict(train=1, val=1, test=1))
    file = tmp_path / "unsafe.odgt"
    write_jsonl(file, [{"ID": "../outside", "gtboxes": []}])
    with pytest.raises(ValueError, match="Invalid CrowdHuman ID"):
        parse(file)


def test_staging_recovers_interrupted_write(tmp_path):
    from src.data.acquire import stage_archive

    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as stream:
        stream.writestr("Images/crowd.jpg", b"full member")
    destination = tmp_path / "staging"
    destination.mkdir()
    image = destination / "crowd.jpg"
    image.write_bytes(b"full")
    assert stage_archive(archive, destination, {"crowd"}) == 1
    assert image.read_bytes() == b"full member"
    assert stage_archive(archive, destination, {"crowd"}) == 1
    image.write_bytes(b"unexpected member")
    with pytest.raises(ValueError, match="Conflicting"):
        stage_archive(archive, destination, {"crowd"})


def test_reviewed_exclusion_documents_replacement(tmp_path):
    from src.common import jsonl
    from src.data.prepare import prepare

    raw = tmp_path / "source"
    fixture_data(raw)
    Image.new("RGB", (64, 64), (23, 45, 67)).save(raw / "8,image.png")
    val = raw / "annotation_val.odgt"
    write_jsonl(val, [*jsonl(val), {"ID": "8,image", "gtboxes": [BOX]}])
    exclusions = {"5,image": {"reason": "reviewed duplicate"}}
    out = tmp_path / "out"
    counts = dict(train=3, val=1, test=2)
    rows = prepare(raw, out, counts, exclusions=exclusions)
    assert len(rows) == 6
    assert "5,image" not in {row["ID"] for row in rows}
    assert {"ID": "5,image", "source": "val", "reason": "reviewed duplicate"} in jsonl(
        out / "manifests/rejections.jsonl")
    with pytest.raises(ValueError, match="exclusions changed"):
        prepare(raw, out, counts)

