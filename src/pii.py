# -*- coding: utf-8 -*-
"""Nhận diện và che thông tin cá nhân (PII) trong nội dung review.

Dùng ở 2 chỗ: Bước 2 (ẩn danh toàn bộ dữ liệu) và trong pipeline tiền xử lý
(để câu mới nhập vào demo cũng được che). Hàm có tính "idempotent": chạy 2 lần
cho kết quả như chạy 1 lần.

THỨ TỰ CHE RẤT QUAN TRỌNG: email -> số điện thoại -> dãy số dài.
Nếu che "dãy 9–16 chữ số" trước, số điện thoại 10 số sẽ bị gán nhầm thành [STK].
"""
from __future__ import annotations

import re

# Email
RE_EMAIL = re.compile(r"[\w.%+-]+@[\w-]+(?:\.[\w-]+)+")

# Số điện thoại VN: 0 hoặc +84/84, đầu số di động 3/5/7/8/9, cho phép dấu cách/chấm/gạch
# giữa các cụm: 0987654321 | 0987 654 321 | 0987.654.321 | +84 987 654 321
RE_PHONE = re.compile(
    r"(?<!\d)(?:\+?84|0)[\s.\-]?[35789]\d(?:[\s.\-]?\d){7}(?!\d)")

# Tổng đài ngắn 1800/1900 (KHÔNG phải PII -> giữ lại vì có ý nghĩa: "gọi 18008098 không ai nghe")
# Số tài khoản / số thẻ / CCCD / serial thẻ cào: 9–16 chữ số liền nhau (có thể có dấu cách)
# Chỉ cho phép dấu cách giữa các cụm số (1234 5678 9012), KHÔNG cho dấu gạch
# -> tránh nhận nhầm ngày tháng "27-08-2026" thành số tài khoản.
RE_LONG_NUMBER = re.compile(r"(?<!\d)\d(?: ?\d){8,15}(?!\d)")
RE_HOTLINE = re.compile(r"(?<!\d)(?:1800|1900)[\s.]?\d{4}(?!\d)")
# Ngày tháng / giờ: KHÔNG phải PII -> tạm giấu đi trước khi che dãy số dài.
# Lỗi thật đã gặp: "00:00 27-08-2026" bị che thành "00:[SO_DAI]".
RE_DATETIME = re.compile(r"\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{1,2}:\d{2}(?::\d{2})?")

PII_TOKENS = {"email": "[EMAIL]", "phone": "[SDT]", "number": "[SO_DAI]"}


def mask_pii(text: str, counter: dict | None = None) -> str:
    """Che PII; nếu truyền `counter` thì đếm số lần che từng loại (để báo cáo)."""
    if not isinstance(text, str) or not text:
        return "" if not isinstance(text, str) else text

    def _sub(pattern, token, key, s):
        new, n = pattern.subn(token, s)
        if counter is not None:
            counter[key] = counter.get(key, 0) + n
        return new

    # Tạm "giấu" số tổng đài 1800/1900 và ngày/giờ để không bị che nhầm thành [SO_DAI]
    protected = RE_HOTLINE.findall(text) + RE_DATETIME.findall(text)
    for i, h in enumerate(protected):
        text = text.replace(h, f"__KEEP{chr(65 + i % 26)}{i}__", 1)

    text = _sub(RE_EMAIL, PII_TOKENS["email"], "email", text)
    text = _sub(RE_PHONE, PII_TOKENS["phone"], "phone", text)
    text = _sub(RE_LONG_NUMBER, PII_TOKENS["number"], "number", text)

    for i, h in enumerate(protected):
        text = text.replace(f"__KEEP{chr(65 + i % 26)}{i}__", h, 1)
    return text
