# -*- coding: utf-8 -*-
"""BƯỚC 2 – ẨN DANH HÓA THÔNG TIN CÁ NHÂN (PII).

Chạy: python src/step2_anonymize.py

Vì sao cần? Review là công khai, nhưng người dùng app nhà mạng hay viết kiểu
"sim 0912xxxxxx của tôi bị trừ tiền", "serial thẻ 1234567890123 nạp không vào".
Nghị định 13/2023/NĐ-CP về bảo vệ dữ liệu cá nhân -> phải che trước khi phân tích.

Đầu vào : data/raw/telecom_reviews_raw.csv
Đầu ra  : data/interim/telecom_reviews_anonymized.csv
          reports/tables/b2_pii_stats.csv     (số lượng PII đã che – số liệu THẬT cho báo cáo)
          reports/tables/b2_pii_examples.csv  (vài ví dụ trước/sau để minh họa)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import ANON_FILE, RAW_FILE, TABLES  # noqa: E402
from src.pii import mask_pii  # noqa: E402

SENSITIVE_COLS = ["user_name", "userName", "user_image", "author"]  # phòng khi file thô có


def main():
    df = pd.read_csv(RAW_FILE)
    print(f"[*] Đọc {len(df):,} dòng từ {RAW_FILE.name}")

    dropped = [c for c in SENSITIVE_COLS if c in df.columns]
    df = df.drop(columns=dropped)
    print(f"[v] Cột định danh bị xóa: {dropped or 'không có (B1 đã không thu thập)'}")

    counter = {}
    for col in ("title", "content"):
        if col in df.columns:
            before = df[col].fillna("").astype(str)
            df[col] = before.map(lambda s: mask_pii(s, counter))
            if col == "content":
                changed = df[before != df[col]]
                examples = pd.DataFrame({"truoc": before[changed.index].head(10),
                                         "sau": changed[col].head(10)})

    n_reviews_with_pii = len(changed)
    stats = pd.DataFrame([
        {"loai_PII": "Email", "so_lan_che": counter.get("email", 0)},
        {"loai_PII": "Số điện thoại", "so_lan_che": counter.get("phone", 0)},
        {"loai_PII": "Dãy số dài (STK/thẻ/CCCD/serial)", "so_lan_che": counter.get("number", 0)},
        {"loai_PII": "Số review chứa ít nhất 1 PII", "so_lan_che": n_reviews_with_pii},
    ])
    stats.to_csv(TABLES / "b2_pii_stats.csv", index=False, encoding="utf-8-sig")
    examples.to_csv(TABLES / "b2_pii_examples.csv", index=False, encoding="utf-8-sig")
    df.to_csv(ANON_FILE, index=False, encoding="utf-8-sig")

    print(stats.to_string(index=False))
    print(f"[v] Đã lưu -> {ANON_FILE}")


if __name__ == "__main__":
    main()
