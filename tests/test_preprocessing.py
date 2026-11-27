# -*- coding: utf-8 -*-
"""Kiểm thử tự động cho các bước tiền xử lý.   Chạy:  pytest -q

Mỗi test là 1 "cam kết" về hành vi của pipeline. Khi bạn sửa từ điển/regex,
chạy lại pytest để chắc chắn không làm hỏng chỗ khác (kiểm thử hồi quy).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pii import mask_pii  # noqa: E402
from src.step1_crawl import parse_appstore_page  # noqa: E402
from src.step3_clean_label import has_letter_or_emoji, is_english  # noqa: E402
from src.text_preprocessor import (g2_normalize_unicode, g3_remove_noise,  # noqa: E402
                                   g4_normalize_teencode, g6_join_negation,
                                   g7_remove_stopwords, preprocess)


# ---------------- PII ----------------
def test_mask_phone_variants():
    for s in ["0912345678", "0912 345 678", "0912.345.678", "+84 912 345 678"]:
        assert mask_pii(f"sđt {s} nhé") == "sđt [SDT] nhé", s


def test_mask_email_and_long_number():
    assert mask_pii("mail a.b@gmail.com") == "mail [EMAIL]"
    assert mask_pii("stk 1902837465123") == "stk [SO_DAI]"


def test_datetime_not_masked():
    # lỗi thật từng gặp: "00:00 27-08-2026" -> "00:[SO_DAI]"
    s = "trước 00:00 27-08-2026 phải nạp"
    assert mask_pii(s) == s


def test_hotline_not_masked():
    assert mask_pii("gọi 18008098 hoài") == "gọi 18008098 hoài"


def test_short_numbers_kept():
    assert mask_pii("gói 4G giá 70000đ") == "gói 4G giá 70000đ"


# ---------------- Unicode & dấu thanh ----------------
def test_nfc_and_lower():
    decomposed = "Tệ"  # "Tệ" gõ kiểu tổ hợp
    assert g2_normalize_unicode(decomposed) == "tệ"


def test_tone_position():
    assert g2_normalize_unicode("hoà mạng khoẻ thuỷ") == "hòa mạng khỏe thủy"
    # âm tiết có âm cuối và "qu" giữ nguyên
    assert g2_normalize_unicode("hoàng toán hoài quý") == "hoàng toán hoài quý"


# ---------------- Làm sạch nhiễu ----------------
def test_elongation():
    assert g3_remove_noise("chánnnnn quáaa đơơơơ") == "chán quá đơ"


def test_elongation_extra():
    assert g3_remove_noise("ròii nhaaa ccc") == "ròi nha cc"


def test_money_and_zero_star():
    assert g3_remove_noise("trừ 700k, gói 50.000đ, 0 sao") == "trừ toktien gói toktien sao0"


def test_profanity_token():
    assert g4_normalize_teencode("app như cc") == "ứng dụng như toktuc"


def test_keep_real_words():
    assert g3_remove_noise("cừu ưu good xoong") == "cừu ưu good xoong"
    assert g3_remove_noise("shopee free feedback cccd") == "shopee free feedback cccd"


def test_emoji_and_stars():
    out = g3_remove_noise("tuyệt 👍 nhưng chậm 😡 5 sao :((")
    assert out == "tuyệt emopos nhưng chậm emoneg sao5 emoneg"


def test_url_html_punct():
    assert g3_remove_noise("xem <b>tại</b> https://viettel.vn !!!") == "xem tại"


# ---------------- Teencode, phủ định, stopwords ----------------
def test_teencode_domain():
    assert g4_normalize_teencode("ko dk dc gói") == "không đăng ký được gói"


def test_negation_join():
    assert g6_join_negation("mạng không ổn chưa nhận") == "mạng không_ổn chưa_nhận"


def test_negation_question_not_joined():
    assert g6_join_negation("có cập_nhật hay không chứ") == "có cập_nhật hay không chứ"
    assert g6_join_negation("đứng không nhỉ") == "đứng không nhỉ"


def test_stopwords_keep_sentiment_words():
    out = g7_remove_stopwords("tôi thấy mạng rất chậm nhưng không_tệ và bị trừ tiền").split()
    for w in ["rất", "nhưng", "không_tệ", "bị"]:
        assert w in out
    for w in ["tôi", "thấy", "và"]:
        assert w not in out


def test_preprocess_never_crashes():
    for x in [None, "", "   ", "😡", 123, "!!!"]:
        assert isinstance(preprocess(x), str)


# ---------------- Bước 1, 3 ----------------
def test_parse_appstore_skips_app_entry():
    data = {"feed": {"entry": [
        {"im:name": {"label": "My Viettel"}},  # phần tử mô tả app
        {"id": {"label": "1"}, "im:rating": {"label": "1"}, "title": {"label": "Tệ"},
         "content": {"label": "mất sóng"}, "updated": {"label": "2026-01-01"},
         "author": {"name": {"label": "Nguyen Van A"}}},
    ]}}
    rows = parse_appstore_page(data, "My Viettel")
    assert len(rows) == 1 and rows[0]["rating"] == 1
    assert "Nguyen" not in str(rows[0])  # không lưu tên người dùng


def test_language_filter():
    assert is_english("This app is very bad and slow")
    assert not is_english("app ko dung dc, qua te")      # tiếng Việt không dấu
    assert not is_english("ứng dụng rất tốt")
    # lỗi thật từng gặp: các câu tiếng Việt dùng chữ "app" bị lọc nhầm
    for t in ["app lag. app lag", "App hay, app xinh", "app xinh. app xinh"]:
        assert not is_english(t), t


def test_has_letter_or_emoji():
    assert has_letter_or_emoji("👍")
    assert not has_letter_or_emoji("!!! 123")
