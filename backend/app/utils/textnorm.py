import unicodedata


def unaccent(s: str) -> str:
    """Lowercase and strip Vietnamese diacritics: 'Đặt cọc trước' -> 'dat coc truoc'."""
    s = unicodedata.normalize("NFD", s.lower()).replace("đ", "d")
    return "".join(c for c in s if unicodedata.category(c) != "Mn")
