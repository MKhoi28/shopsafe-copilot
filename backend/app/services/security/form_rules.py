"""Parses html_snippet with the stdlib parser (never executes anything) and flags sensitive inputs,
cross-origin form actions and hidden iframes."""
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

from app.services.security.domain import parse_url
from app.services.security.types import Signal
from app.utils.textnorm import unaccent

SKIP_TYPES = {"hidden", "submit", "button", "checkbox", "radio", "image", "reset", "file", "range", "color"}
HIGH_KINDS = ("otp", "pin", "cvv", "card_number", "cccd")        # sensitive on their own
KIND_LABEL_VI = {"password": "mật khẩu", "otp": "mã OTP", "pin": "mã PIN", "card_number": "số thẻ",
                 "cvv": "mã CVV", "cccd": "số CCCD/CMND"}

_PATTERNS = {
    "otp": re.compile(r"\botp\b|ma xac thuc|ma xac nhan|ma bao mat|one time|sms code|smart otp"),
    "pin": re.compile(r"\bpin\b|ma pin|mat khau giao dich"),
    "cvv": re.compile(r"\bcvv\b|\bcvc\b|\bcid\b|cc csc|ma bao mat the"),
    "card_number": re.compile(r"card ?num|so the\b|cc number|credit card|so tai khoan the"),
    "cccd": re.compile(r"\bcccd\b|\bcmnd\b|can cuoc|chung minh nhan dan|so dinh danh"),
    "password": re.compile(r"password|passwd|\bpwd\b|mat khau|matkhau"),
}
_AUTOCOMPLETE = {"one-time-code": "otp", "cc-number": "card_number", "cc-csc": "cvv"}


class _FormParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.forms: list[dict] = []
        self.inputs: list[dict] = []
        self.iframes: list[dict] = []
        self.labels_for: dict[str, str] = {}
        self.text: list[str] = []
        self._label: dict | None = None
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        a = {k: (v or "") for k, v in attrs}
        if tag == "form":
            self.forms.append({"action": a.get("action", "")})
        elif tag == "label":
            self._label = {"for": a.get("for"), "text": [], "inputs": []}
        elif tag == "input":
            item = {**a, "form_idx": len(self.forms) - 1, "label": ""}
            self.inputs.append(item)
            if self._label is not None:
                self._label["inputs"].append(item)
        elif tag == "iframe":
            self.iframes.append(a)
        elif tag in ("script", "style"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag == "label" and self._label is not None:
            text = " ".join(self._label["text"]).strip()
            for item in self._label["inputs"]:
                item["label"] = text
            if self._label["for"]:
                self.labels_for[self._label["for"]] = text
            self._label = None
        elif tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if self._skip:
            return
        self.text.append(data)
        if self._label is not None:
            self._label["text"].append(data)


def _is_hidden_iframe(a: dict) -> bool:
    style = re.sub(r"\s+", "", a.get("style", "").lower())
    return (
        "hidden" in a
        or "display:none" in style or "visibility:hidden" in style or "left:-" in style
        or a.get("width", "").strip() in {"0", "1"} or a.get("height", "").strip() in {"0", "1"}
    )


def classify_input(item: dict) -> set[str]:
    kinds: set[str] = set()
    t = (item.get("type") or "text").lower()
    if t in SKIP_TYPES:
        return kinds
    if t == "password":
        kinds.add("password")
    ac = (item.get("autocomplete") or "").lower()
    for key, kind in _AUTOCOMPLETE.items():
        if key in ac:
            kinds.add(kind)
    hay = unaccent(" ".join(item.get(k, "") for k in ("name", "id", "placeholder", "aria-label", "label")))
    hay = re.sub(r"[_\-.\[\]]", " ", hay)
    for kind, rx in _PATTERNS.items():
        if rx.search(hay):
            kinds.add(kind)
    return kinds


@dataclass
class FormResult:
    signals: list[Signal] = field(default_factory=list)
    suspicious_fields: list[str] = field(default_factory=list)    # canonical kinds, in page order
    visible_text: str = ""
    sensitive: bool = False                                        # high-sensitivity input on an unofficial page

    @property
    def points(self) -> int:
        return min(100, sum(s.points for s in self.signals))


def analyze_forms(html: str, page_registrable: str | None, official: bool, brand_context: bool) -> FormResult:
    res = FormResult()
    if not html or not html.strip():
        return res
    parser = _FormParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception:                       # malformed snippet: keep whatever was parsed
        pass
    res.visible_text = re.sub(r"\s+", " ", " ".join(parser.text)).strip()
    if official:                            # trusted brand domain: no form findings
        return res

    for item in parser.inputs:
        if not item["label"] and item.get("id") in parser.labels_for:
            item["label"] = parser.labels_for[item["id"]]

    ordered: list[str] = []
    for item in parser.inputs:
        for kind in sorted(classify_input(item)):
            if kind not in ordered:
                ordered.append(kind)

    high = [k for k in ordered if k in HIGH_KINDS]
    password_counts = "password" in ordered and (brand_context or bool(high))
    shown = [k for k in ordered if k in HIGH_KINDS or (k == "password" and password_counts)]
    res.suspicious_fields = shown

    if high or (password_counts and brand_context):
        res.sensitive = True
        names = ", ".join(KIND_LABEL_VI[k] for k in shown)
        pts = min(60, 40 + (10 if len(shown) >= 2 else 0))
        res.signals.append(Signal(
            "SENSITIVE_FORM_FIELDS", "high", pts,
            f"Biểu mẫu thu thập thông tin nhạy cảm ({names}) trên trang không chính thức.",
            public_code="SENSITIVE_OTP_PIN_FORM", evidence={"fields": shown}))

    if page_registrable:
        for f in parser.forms:
            action = (f.get("action") or "").strip()
            if not action.lower().startswith(("http://", "https://")):
                continue
            target = parse_url(action)
            if target and target.registrable != page_registrable:
                res.signals.append(Signal(
                    "CROSS_ORIGIN_FORM_ACTION", "high" if res.sensitive else "medium", 25 if res.sensitive else 15,
                    f"Biểu mẫu gửi dữ liệu sang tên miền khác ({target.registrable}).",
                    evidence={"action_domain": target.registrable}))
                break

    if any(_is_hidden_iframe(a) for a in parser.iframes):
        res.signals.append(Signal("HIDDEN_IFRAME", "medium", 15, "Trang chứa khung ẩn (iframe) có thể thu thập dữ liệu."))
    return res
