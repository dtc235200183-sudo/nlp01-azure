# -*- coding: utf-8 -*-
"""BƯỚC 3 – LÀM SẠCH SƠ BỘ VÀ GÁN NHÃN 2 LỚP.

Chạy: python src/step3_clean_label.py

Các thao tác (theo thứ tự) và lý do:
  3.1 Ghép tiêu đề + nội dung (App Store có tiêu đề riêng, thường mang cảm xúc
      mạnh như "Quá tệ!"). Google Play không có tiêu đề.
  3.2 Chuẩn hóa khoảng trắng, xuống dòng.
  3.3 Bỏ review rỗng hoặc chỉ toàn số/ký tự đặc biệt (không có chữ, không có emoji).
  3.4 Bỏ review trùng mã (do crawl nhiều lần).
  3.5 Bỏ review trùng NỘI DUNG. Lý do quan trọng: nếu cùng câu "app như cc"
      nằm cả ở tập train lẫn tập test thì mô hình "học thuộc" -> điểm test cao
      giả tạo (rò rỉ dữ liệu). Đồng thời thống kê các câu trùng nhưng MÂU THUẪN
      nhãn (cùng câu, người cho 1★ người cho 5★) -> minh chứng nhiễu nhãn.
  3.6 Lọc review tiếng Anh (đề tài xử lý tiếng Việt).
  3.7 Gán nhãn: 1–2★ -> 0 (Tiêu cực), 4–5★ -> 1 (Tích cực), 3★ -> tách riêng.

Đầu vào : data/interim/telecom_reviews_anonymized.csv
Đầu ra  : data/interim/telecom_reviews_clean.csv   (dữ liệu 2 lớp)
          data/interim/telecom_reviews_3star.csv   (review 3★ để dành cho mở rộng 3 lớp)
          reports/tables/b3_cleaning_log.csv       (số dòng sau mỗi bước – bảng cho báo cáo)
          reports/tables/b3_conflicting_labels.csv (câu trùng mà nhãn mâu thuẫn)
"""
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (ANON_FILE, CLEAN_FILE, LABEL_NAMES, NEG_RATINGS,  # noqa: E402
                        NEUTRAL_FILE, POS_RATINGS, TABLES)

VI_CHARS = set("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")
# "app" cố ý KHÔNG nằm trong danh sách: người Việt dùng "app" rất nhiều (lỗi thật đã gặp:
# "app lag. app lag", "App hay, app xinh" bị lọc nhầm thành tiếng Anh)
EN_COMMON = {"the", "is", "and", "to", "a", "it", "i", "you", "this", "not", "my",
             "for", "of", "in", "can", "very", "good", "bad", "please", "with", "but",
             "be", "are", "was", "have", "use", "when", "me", "no", "do", "on", "so"}
VI_NO_ACCENT = {"ko", "k", "khong", "dc", "duoc", "qua", "mang", "sim", "goi", "cuoc",
                "nap", "tien", "the", "dung", "toi", "minh", "lam", "roi", "nhu", "gi",
                "hay", "xinh", "lag", "oke", "okii", "okiii", "nha", "nhe", "luon"}


def has_letter_or_emoji(s: str) -> bool:
    for ch in s:
        if ch.isalpha():
            return True
        if unicodedata.category(ch) == "So":  # So = Symbol other (emoji thuộc nhóm này)
            return True
    return False


def is_english(s: str) -> bool:
    """Heuristic đơn giản: không có chữ cái tiếng Việt có dấu, >= 3 từ, và
    >= 40% số từ nằm trong danh sách từ tiếng Anh phổ biến."""
    low = s.lower()
    if any(ch in VI_CHARS for ch in low):
        return False
    words = re.findall(r"[a-z']+", low)
    if len(words) < 3:
        return False
    if sum(w in VI_NO_ACCENT for w in words) / len(words) >= 0.2:  # tiếng Việt không dấu
        return False
    return sum(w in EN_COMMON for w in words) / len(words) >= 0.4


def main():
    df = pd.read_csv(ANON_FILE)
    log = [("Dữ liệu sau ẩn danh (đầu vào B3)", len(df))]

    # 3.1 + 3.2 Ghép tiêu đề và chuẩn hóa khoảng trắng
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["content"] = df["content"].fillna("").astype(str).str.strip()
    # Nhiều người gõ tiêu đề giống hệt nội dung ("App hay" / "App hay") -> chỉ giữ 1 lần
    def join_title(r):
        t, c = r.title, r.content
        if not t or t.lower() == c.lower() or c.lower().startswith(t.lower()):
            return c
        return f"{t}. {c}"
    df["text"] = df.apply(join_title, axis=1)
    df["text"] = df["text"].str.replace(r"[\r\n\t]+", " ", regex=True) \
                           .str.replace(r"\s+", " ", regex=True).str.strip()

    # 3.3 Bỏ review rỗng / vô nghĩa
    df = df[df["text"].map(has_letter_or_emoji)]
    log.append(("Bỏ review rỗng hoặc không có chữ/emoji", len(df)))

    # 3.4 Trùng mã review
    df = df.drop_duplicates(subset="review_id")
    log.append(("Bỏ review trùng mã (crawl lặp)", len(df)))

    # 3.5 Trùng nội dung + thống kê mâu thuẫn nhãn
    df["_key"] = df["text"].str.lower().map(lambda s: unicodedata.normalize("NFC", s))
    df["_sent"] = df["rating"].map(lambda r: "neg" if r in NEG_RATINGS
                                   else "pos" if r in POS_RATINGS else "neu")
    # Mâu thuẫn = cùng 1 câu mà có cả người cho Tiêu cực (1–2★) lẫn Tích cực (4–5★)
    grp = df.groupby("_key")["_sent"].agg(set)
    conflict_keys = grp[grp.map(lambda s: {"neg", "pos"} <= s)].index
    conflicts = (df[df["_key"].isin(conflict_keys) & (df["_sent"] != "neu")]
                 .groupby("_key")["rating"].agg(lambda x: sorted(x.tolist()))
                 .reset_index().rename(columns={"_key": "text", "rating": "cac_muc_sao"}))
    conflicts.to_csv(TABLES / "b3_conflicting_labels.csv", index=False, encoding="utf-8-sig")
    df = df.drop_duplicates(subset="_key", keep="first")
    log.append(("Bỏ review trùng nội dung", len(df)))

    # 3.6 Lọc tiếng Anh
    eng = df["text"].map(is_english)
    df[eng][["text", "rating"]].head(50).to_csv(TABLES / "b3_english_examples.csv",
                                                index=False, encoding="utf-8-sig")
    df = df[~eng]
    log.append(("Bỏ review tiếng Anh", len(df)))

    # 3.7 Gán nhãn 2 lớp
    neutral = df[df["rating"] == 3]
    neutral.drop(columns=["_key", "_sent"]).to_csv(NEUTRAL_FILE, index=False, encoding="utf-8-sig")
    df = df[df["rating"].isin(NEG_RATINGS | POS_RATINGS)].copy()
    df["label"] = df["rating"].isin(POS_RATINGS).astype(int)
    df["label_name"] = df["label"].map(LABEL_NAMES)
    log.append(("Tách review 3★ ra file riêng -> dữ liệu 2 lớp", len(df)))

    df = df.drop(columns=["_key", "_sent"]).reset_index(drop=True)
    df.to_csv(CLEAN_FILE, index=False, encoding="utf-8-sig")

    log_df = pd.DataFrame(log, columns=["buoc", "so_dong_con_lai"])
    log_df["so_dong_bi_loai"] = (-log_df["so_dong_con_lai"].diff()).fillna(0).astype(int)
    log_df.to_csv(TABLES / "b3_cleaning_log.csv", index=False, encoding="utf-8-sig")

    print(log_df.to_string(index=False))
    print(f"\n[i] Câu trùng mà nhãn mâu thuẫn: {len(conflicts)} (xem b3_conflicting_labels.csv)")
    print(f"[i] Review 3★ để dành: {len(neutral):,}")
    print("[i] Phân bố nhãn:\n" + df["label_name"].value_counts().to_string())
    print(f"[v] Đã lưu -> {CLEAN_FILE}")


if __name__ == "__main__":
    main()
