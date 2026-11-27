# -*- coding: utf-8 -*-
"""PIPELINE TIỀN XỬ LÝ VĂN BẢN TIẾNG VIỆT – 7 giai đoạn.

    Văn bản thô
      │ G1  Che thông tin cá nhân (PII)        "sđt 0912345678"   -> "sđt [SDT]"
      │ G2  Chuẩn hóa Unicode + dấu thanh      "hoà" (kiểu mới)   -> "hòa"; chữ thường
      │ G3  Làm sạch nhiễu                     URL, HTML, emoji -> emopos/emoneg,
      │                                        "chánnnn" -> "chán", "quáaa" -> "quá",
      │                                        "5 sao" -> "sao5", bỏ dấu câu và số lẻ
      │ G4  Chuẩn hóa teencode + viết tắt      "ko dk dc" -> "không đăng ký được"
      │ G5  Tách từ (word segmentation)        "đăng ký" -> "đăng_ký"
      │ G6  Gộp phủ định                       "không được" -> "không_được"
      │ G7  Bỏ từ dừng có kiểm soát            bỏ "và, của, tôi..." nhưng GIỮ "không, rất, bị"
      ▼
    Văn bản sạch (các token cách nhau bởi dấu cách)

Mỗi giai đoạn là 1 hàm riêng -> dễ kiểm thử (tests/), dễ bật/tắt để làm
thí nghiệm "ablation" ở bước huấn luyện (ví dụ: có/không gộp phủ định).

Hàm `preprocess(text, stats)` nhận thêm dict `stats` để ĐẾM số lần mỗi giai
đoạn thực sự thay đổi dữ liệu -> bảng thống kê THẬT cho báo cáo.
"""
from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter

from .pii import mask_pii
from .resources import (NEG_EMOJI, NEG_EMOTICONS, NEGATIONS, POS_EMOJI, POS_EMOTICONS,
                        STOPWORDS, TEENCODE)

# ======================= Chọn bộ tách từ =======================
SEGMENTER = "none"
try:
    from pyvi import ViTokenizer  # type: ignore

    def _segment(text: str) -> str:
        return ViTokenizer.tokenize(text)

    SEGMENTER = "pyvi"
except ImportError:
    try:
        from underthesea import word_tokenize  # type: ignore

        def _segment(text: str) -> str:
            return word_tokenize(text, format="text")

        SEGMENTER = "underthesea"
    except ImportError:
        def _segment(text: str) -> str:  # dự phòng: không tách từ ghép
            return text

# ======================= Regex dùng chung =======================
RE_HTML = re.compile(r"<[^>]+>")
RE_URL = re.compile(r"https?://\S+|www\.\S+")
RE_REPEAT3 = re.compile(r"([^\W\d_])\1{2,}")      # 3+ CHỮ CÁI giống hệt liên tiếp (không đụng số)
RE_STARS = re.compile(r"\b([0-5])\s*(sao|⭐|\*)")   # "5 sao", "0 sao", "1*" -> "sao5", "sao0", "sao1"
# Số tiền: "70k", "50.000đ", "2 triệu", "5tr" -> "toktien" (giá trị cụ thể không mang cảm xúc,
# nhưng việc nhắc tới TIỀN thì có – thường là phàn nàn bị trừ tiền)
RE_MONEY = re.compile(r"\b\d+(?:[.,]\d+)*\s*(?:k|đ|d|vnd|vnđ|nghìn|ngàn|triệu|tr|củ)\b")
RE_NUMBER = re.compile(r"\b\d+\b")
RE_NON_WORD = re.compile(r"[^\w\s]")
RE_SPACES = re.compile(r"\s+")
# Token đặc biệt viết liền, không dấu gạch dưới để bộ tách từ không cắt vụn
PII_MAP = {"[SDT]": " toksdt ", "[EMAIL]": " tokemail ", "[SO_DAI]": " tokso "}

# Chuẩn hóa vị trí dấu thanh: kiểu mới (hoà, khoẻ, thuỷ) -> kiểu cũ (hòa, khỏe, thủy).
# Hai kiểu hiển thị khác nhau nên máy coi là 2 từ khác nhau. Chọn kiểu cũ vì phổ biến hơn.
_TONE_PAIRS = {
    "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
    "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
    "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
}
# Chỉ áp dụng cho ÂM TIẾT MỞ (không có chữ cái nào phía sau): "hoà" -> "hòa".
# Âm tiết có phụ âm/nguyên âm cuối (hoàng, toán, hoài) thì 2 kiểu viết giống nhau -> không đổi.
# Không đổi khi đứng sau "q" (quý, quỳ là chuẩn).
RE_TONE = re.compile(r"(?<!q)(" + "|".join(_TONE_PAIRS) + r")(?![^\W\d_])")

_TONE_MARKS = {"̀", "́", "̃", "̉", "̣"}  # huyền sắc ngã hỏi nặng
_VOWELS = set("aăâeêioôơuưy")
# "oo" có thật trong tiếng Việt (xoong, boong); "ee" rất phổ biến trong từ mượn tiếng Anh
# (shopee, free, feedback) -> không rút gọn 2 chữ này. Các nguyên âm khác không đứng đôi.
_DOUBLE_OK = {"o", "e"}


def _strip_tone(ch: str) -> str:
    """Bỏ DẤU THANH nhưng giữ dấu mũ/móc: 'ừ' -> 'ư', 'á' -> 'a' (ư khác u)."""
    d = unicodedata.normalize("NFD", ch)
    return unicodedata.normalize("NFC", "".join(c for c in d if c not in _TONE_MARKS))


def _bump(stats, key, n=1):
    if stats is not None and n:
        stats[key] = stats.get(key, 0) + n


# ======================= 7 giai đoạn =======================
def g1_mask_pii(text: str, stats=None) -> str:
    c = {}
    out = mask_pii(text, c)
    _bump(stats, "g1_pii", sum(c.values()))
    return out


def g2_normalize_unicode(text: str, stats=None) -> str:
    nfc = unicodedata.normalize("NFC", text)
    _bump(stats, "g2_nfc_fixed_docs", int(nfc != text))
    low = nfc.lower()
    out, n = RE_TONE.subn(lambda m: _TONE_PAIRS[m.group(1)], low)
    _bump(stats, "g2_tone_fixed", n)
    return out


def _collapse_elongation(word: str) -> str:
    """'quáa' -> 'quá', 'tệee' -> 'tệ': bỏ nguyên âm KHÔNG dấu thanh đứng ngay sau
    nguyên âm CÓ dấu thanh cùng gốc. Giữ 'ưu', 'cừu' (ư ≠ u), giữ 'good', 'xoong'
    (hai chữ o đều không dấu -> không phải kéo dài kiểu Việt)."""
    if len(word) >= 3 and len(set(word)) == 1:  # "ccc", "kkk" -> "cc", "kk" (giữ nghĩa viết tắt)
        return word[:2]
    word = RE_REPEAT3.sub(r"\1", word)
    out = []
    for ch in word:
        if out and ch in _VOWELS:
            if out[-1] != ch and _strip_tone(out[-1]) == ch:  # "quáa" -> "quá"
                continue
            if out[-1] == ch and ch not in _DOUBLE_OK:        # "ròii" -> "ròi"
                continue
        out.append(ch)
    return "".join(out)


def g3_remove_noise(text: str, stats=None) -> str:
    text = html.unescape(text)
    text = RE_HTML.sub(" ", text)
    text, n = RE_URL.subn(" ", text)
    _bump(stats, "g3_url", n)
    for k, v in PII_MAP.items():
        text = text.replace(k.lower(), v)
    # emoticon dạng ký tự trước (":((" phải xử lý trước ":(")
    for e in NEG_EMOTICONS:
        if e in text:
            _bump(stats, "g3_emoji", text.count(e))
            text = text.replace(e, " emoneg ")
    for e in POS_EMOTICONS:
        if e in text:
            _bump(stats, "g3_emoji", text.count(e))
            text = text.replace(e, " emopos ")
    chars = []
    for ch in text:
        if ch in POS_EMOJI:
            chars.append(" emopos ")
            _bump(stats, "g3_emoji")
        elif ch in NEG_EMOJI:
            chars.append(" emoneg ")
            _bump(stats, "g3_emoji")
        elif unicodedata.category(ch) in ("So", "Sk", "Cs", "Mn") and ch != "_":
            chars.append(" ")  # emoji khác / ký hiệu không rõ cảm xúc
        else:
            chars.append(ch)
    text = "".join(chars)
    text = RE_STARS.sub(r" sao\1 ", text)
    text, n = RE_MONEY.subn(" toktien ", text)
    _bump(stats, "g3_money", n)
    text = RE_NON_WORD.sub(" ", text)
    words = []
    for w in text.split():
        w2 = w if w in TEENCODE else _collapse_elongation(w)  # giữ "cccd" để G4 xử lý
        _bump(stats, "g3_elongation", int(w2 != w))
        words.append(w2)
    text = " ".join(words)
    text = RE_NUMBER.sub(" ", text)
    return RE_SPACES.sub(" ", text).strip()


def g4_normalize_teencode(text: str, stats=None, hits: Counter | None = None) -> str:
    out = []
    for w in text.split():
        if w in TEENCODE and TEENCODE[w] != w:
            out.append(TEENCODE[w])
            _bump(stats, "g4_teencode")
            if hits is not None:
                hits[f"{w} -> {TEENCODE[w]}"] += 1
        else:
            out.append(w)
    return " ".join(out)


def g5_segment(text: str, stats=None) -> str:
    out = _segment(text)
    _bump(stats, "g5_compound_words", out.count("_") - text.count("_"))
    return out


# "không" đứng sau "hay"/"có ... hay" là từ HỎI ("có lên hay không"), không phải phủ định;
# và không gộp với trợ từ cuối câu ("không chứ", "không nhỉ").
_QUESTION_BEFORE = {"hay", "hoặc"}
_PARTICLES_AFTER = {"chứ", "nhỉ", "à", "ạ", "hả", "vậy", "nhé", "nha", "ta", "ha", "hở"}


def g6_join_negation(text: str, stats=None) -> str:
    toks, out, i = text.split(), [], 0
    while i < len(toks):
        is_question = i > 0 and toks[i - 1] in _QUESTION_BEFORE
        if (toks[i] in NEGATIONS and i + 1 < len(toks) and not is_question
                and toks[i + 1] not in _PARTICLES_AFTER):
            out.append(f"{toks[i]}_{toks[i + 1]}")
            _bump(stats, "g6_negation")
            i += 2
        else:
            out.append(toks[i])
            i += 1
    return " ".join(out)


def g7_remove_stopwords(text: str, stats=None) -> str:
    toks = text.split()
    kept = [t for t in toks if t not in STOPWORDS]
    _bump(stats, "g7_stopwords", len(toks) - len(kept))
    return " ".join(kept)


STAGES = [
    ("G1 Che PII", g1_mask_pii),
    ("G2 Unicode + dấu thanh + chữ thường", g2_normalize_unicode),
    ("G3 Làm sạch nhiễu", g3_remove_noise),
    ("G4 Chuẩn hóa teencode", g4_normalize_teencode),
    ("G5 Tách từ", g5_segment),
    ("G6 Gộp phủ định", g6_join_negation),
    ("G7 Bỏ từ dừng", g7_remove_stopwords),
]


def preprocess(text, stats: dict | None = None, hits: Counter | None = None,
               use_negation: bool = True, use_stopwords: bool = True) -> str:
    if not isinstance(text, str):
        return ""
    t = g1_mask_pii(text, stats)
    t = g2_normalize_unicode(t, stats)
    t = g3_remove_noise(t, stats)
    t = g4_normalize_teencode(t, stats, hits)
    t = g5_segment(t, stats)
    if use_negation:
        t = g6_join_negation(t, stats)
    if use_stopwords:
        t = g7_remove_stopwords(t, stats)
    return t


def trace(text: str) -> list[tuple[str, str]]:
    """Trả về kết quả sau TỪNG giai đoạn – dùng minh họa trong báo cáo."""
    steps, t = [("Văn bản gốc", text)], text
    for name, fn in STAGES:
        t = fn(t)
        steps.append((name, t))
    return steps


# ============ Bọc thành Transformer của scikit-learn (dùng ở bước huấn luyện) ============
try:
    from sklearn.base import BaseEstimator, TransformerMixin

    class VietnameseTextPreprocessor(BaseEstimator, TransformerMixin):
        """Đặt được vào sklearn Pipeline -> lưu .joblib chung với mô hình."""

        def __init__(self, use_negation: bool = True, use_stopwords: bool = True):
            self.use_negation = use_negation
            self.use_stopwords = use_stopwords

        def fit(self, X, y=None):
            return self

        def transform(self, X):
            return [preprocess(x, use_negation=self.use_negation,
                               use_stopwords=self.use_stopwords) for x in X]
except ImportError:  # pragma: no cover
    pass
