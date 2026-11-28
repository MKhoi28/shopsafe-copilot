"""Unit tests for the hybrid real + synthetic Vietnamese dataset builder."""

from __future__ import annotations

import json
from pathlib import Path

from ml.data.prepare_hybrid_dataset import (
    build_hybrid_datasets,
    deartifact_pii_tokens,
    is_financial_phishing_sms,
    load_vietnamese_sms_csv,
    load_vispamreviews_csv,
)
from ml.src.schemas import SCAM_LABEL2ID, SEEDING_LABEL2ID


def _write_sample_vispam_csv(path: Path) -> None:
    content = (
        "dataset,type,index,Comment,Label,SpamLabel\n"
        'ViSpamReviews,train,0,"Tai nghe âm bass ổn, đeo 2 tiếng hơi nóng",0,0\n'
        'ViSpamReviews,train,1,"Giao hàng nhanh 10/10 nhận xu ạ",1,1\n'
        'ViSpamReviews,dev,2,"Chưa dùng nhưng đóng gói đẹp cho 5 sao",1,2\n'
        'ViSpamReviews,test,3,"Sản phẩm chính hãng check seri ok",0,0\n'
        'ViSpamReviews,test,4,"Dhnxncbcncncncncnncncnc",1,3\n'
    )
    path.write_text(content, encoding="utf-8")


def _write_sample_sms_csv(path: Path) -> None:
    # Include UTF-8 BOM (\ufeff) exactly as published on Hugging Face
    content = (
        "\ufeffmessage,label\n"
        '"Ma OTP xac thuc GD la [NUMBER], so tien [MONEY] tai [BANK_ACC]",0\n'
        '"GHTK - Don hang cua ban se giao trong [DATE]",0\n'
        '"Tai khoan cua ban dang dang nhap thiet bi khac, vao https://vietcombank.vn-gll.top doi mat khau",1\n'
        '"(ACB) Phat hien giao dich la [MONEY], dang nhap https://acb.i-pay.vip nhap OTP ngay",1\n'
        '"COVID chua co thuoc dac tri, xem video tu luyen tai day",1\n'
    )
    path.write_text(content, encoding="utf-8")


def test_load_vispamreviews_csv_preserves_official_splits_and_labels(tmp_path: Path):
    csv_path = tmp_path / "ViSpamReviews.csv"
    _write_sample_vispam_csv(csv_path)

    train_rows, test_rows = load_vispamreviews_csv(csv_path)
    assert len(train_rows) == 3  # train + dev
    assert len(test_rows) == 2
    assert {r["label"] for r in train_rows} == {0, 1}
    assert {r["label"] for r in test_rows} == {0, 1}
    assert all(r["source"] == "uit_vispamreviews" for r in train_rows + test_rows)


def test_load_vietnamese_sms_csv_handles_utf8_bom_and_filters_phishing(tmp_path: Path):
    csv_path = tmp_path / "sms.csv"
    _write_sample_sms_csv(csv_path)

    clean_rows, imp_rows, dropped = load_vietnamese_sms_csv(csv_path, seed=42)
    assert len(clean_rows) == 2
    assert len(imp_rows) == 2  # Both bank phishing SMS kept
    assert dropped == 1  # Unrelated COVID spam filtered out
    assert all(r["label"] == SCAM_LABEL2ID["clean"] for r in clean_rows)
    assert all(r["label"] == SCAM_LABEL2ID["impersonation"] for r in imp_rows)


def test_is_financial_phishing_sms_distinguishes_phishing_from_generic_spam():
    assert is_financial_phishing_sms(
        "Tai khoan Vietcombank sap bi khoa, dang nhap https://vcb-check.top xac thuc OTP"
    )
    assert is_financial_phishing_sms(
        "Chuc mung trung thuong 500k MoMo, bam link nhan qua ngay"
    )
    assert not is_financial_phishing_sms(
        "Chua benh bang thien dinh, xem video suc khoe moi ngay"
    )


def test_deartifact_pii_tokens_replaces_brackets_without_real_pii():
    import random

    text = "Chuyen [MONEY] vao [BANK_ACC] goi [PHONE] truoc [DATE]"
    replaced = deartifact_pii_tokens(text, random.Random(1), replace_prob=1.0)
    assert "[MONEY]" not in replaced
    assert "[BANK_ACC]" not in replaced
    assert "[PHONE]" not in replaced
    assert "[DATE]" not in replaced
    # Kept untouched when replace_prob=0.0
    kept = deartifact_pii_tokens(text, random.Random(1), replace_prob=0.0)
    assert kept == text


def test_build_hybrid_datasets_offline_produces_balanced_splits_and_stats(tmp_path: Path):
    vispam_csv = tmp_path / "ViSpamReviews.csv"
    sms_train_csv = tmp_path / "sms_train.csv"
    sms_test_csv = tmp_path / "sms_test.csv"
    _write_sample_vispam_csv(vispam_csv)
    _write_sample_sms_csv(sms_train_csv)
    _write_sample_sms_csv(sms_test_csv)

    out_dir = tmp_path / "processed"
    stats = build_hybrid_datasets(
        output_dir=out_dir,
        vispam_csv=vispam_csv,
        sms_train_csv=sms_train_csv,
        sms_test_csv=sms_test_csv,
        syn_seeding_fake=40,
        syn_seeding_auth=20,
        syn_scam_per_class=40,
        seed=42,
    )

    for task in ("seeding", "scam"):
        assert (out_dir / task / "train.jsonl").is_file()
        assert (out_dir / task / "test.jsonl").is_file()

    # Seeding test split preserves real UIT-ViSpamReviews test rows exclusively
    seeding_test = [
        json.loads(line)
        for line in (out_dir / "seeding" / "test.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(seeding_test) == 2
    assert all(r["source"] == "uit_vispamreviews" for r in seeding_test)
    assert {r["label"] for r in seeding_test} == set(SEEDING_LABEL2ID.values())

    # Scam test split covers all 4 classes and has zero synthetic template leakage
    scam_train = [
        json.loads(line)
        for line in (out_dir / "scam" / "train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    scam_test = [
        json.loads(line)
        for line in (out_dir / "scam" / "test.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {r["label"] for r in scam_train} == set(SCAM_LABEL2ID.values())
    assert {r["label"] for r in scam_test} == set(SCAM_LABEL2ID.values())

    train_syn_groups = {r["group_id"] for r in scam_train if r["source"] == "synthetic"}
    test_syn_groups = {r["group_id"] for r in scam_test if r["source"] == "synthetic"}
    assert train_syn_groups.isdisjoint(test_syn_groups)

    assert stats["mode"] == "hybrid_real_plus_synthetic"
    assert (out_dir / "dataset_stats.json").is_file()
