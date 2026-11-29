from app.utils.textnorm import unaccent


def test_unaccent():
    assert unaccent("Đặt cọc trước") == "dat coc truoc"
    assert unaccent("CK TRƯỚC") == "ck truoc"
