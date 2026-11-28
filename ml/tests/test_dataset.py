import json
from pathlib import Path

from ml.data.generate_dataset import (
    build_all_datasets,
    generate_scam_records,
    generate_seeding_records,
    split_by_template_group,
    strip_vn_accents,
)
from ml.src.schemas import SCAM_LABEL2ID, SEEDING_LABEL2ID


def test_strip_vn_accents_handles_d_and_diacritics():
    assert strip_vn_accents("Đặt cọc trước 500k giữ hàng") == "Dat coc truoc 500k giu hang"
    assert strip_vn_accents("giao hàng rất nhanh") == "giao hang rat nhanh"


def test_seeding_records_balanced_and_valid_schema():
    records = generate_seeding_records(n_per_class=100, seed=42)
    assert len(records) == 200
    labels = [r["label"] for r in records]
    assert labels.count(SEEDING_LABEL2ID["authentic"]) == 100
    assert labels.count(SEEDING_LABEL2ID["seeding"]) == 100
    for rec in records:
        assert isinstance(rec["text"], str) and len(rec["text"]) >= 5
        assert isinstance(rec["group_id"], str) and len(rec["group_id"]) > 0
        assert rec["label_name"] in SEEDING_LABEL2ID


def test_scam_records_balanced_across_four_classes():
    records = generate_scam_records(n_per_class=80, seed=42)
    assert len(records) == 320
    for name, idx in SCAM_LABEL2ID.items():
        assert sum(1 for r in records if r["label"] == idx) == 80
        assert sum(1 for r in records if r["label_name"] == name) == 80


def test_group_split_has_zero_template_leakage_and_all_classes():
    records = generate_scam_records(n_per_class=80, seed=42)
    train, test = split_by_template_group(records, test_ratio=0.2, seed=42)
    assert len(train) > 0 and len(test) > 0
    assert len(train) + len(test) == len(records)

    train_groups = {r["group_id"] for r in train}
    test_groups = {r["group_id"] for r in test}
    assert train_groups.isdisjoint(test_groups), "Template leakage detected!"

    assert {r["label"] for r in train} == set(SCAM_LABEL2ID.values())
    assert {r["label"] for r in test} == set(SCAM_LABEL2ID.values())


def test_build_all_datasets_writes_jsonl_and_stats(tmp_path: Path):
    stats = build_all_datasets(
        output_dir=tmp_path,
        n_seeding_per_class=60,
        n_scam_per_class=40,
        seed=7,
    )
    for task in ("seeding", "scam"):
        train_file = tmp_path / task / "train.jsonl"
        test_file = tmp_path / task / "test.jsonl"
        assert train_file.exists()
        assert test_file.exists()
        first_row = json.loads(train_file.read_text(encoding="utf-8").splitlines()[0])
        assert {"text", "label", "label_name", "group_id"} <= set(first_row.keys())
    assert (tmp_path / "dataset_stats.json").exists()
    assert stats["seeding"]["total"] == 120
    assert stats["scam"]["total"] == 160
