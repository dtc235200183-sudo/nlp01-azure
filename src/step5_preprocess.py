# -*- coding: utf-8 -*-
"""BƯỚC 5 – TIỀN XỬ LÝ VĂN BẢN cho toàn bộ dữ liệu + thống kê hiệu quả.

Chạy: python src/step5_preprocess.py

Đầu vào : data/interim/telecom_reviews_clean.csv
Đầu ra  :
  data/processed/telecom_reviews_preprocessed.csv  -> dữ liệu dùng để huấn luyện
  reports/tables/b5_preprocessing_stats.csv   Bảng "trước – sau" (từ vựng, độ dài...) + số lần
                                              mỗi giai đoạn thực sự tác động -> SỐ LIỆU THẬT
  reports/tables/b5_before_after_samples.csv  12 mẫu thật trước/sau (6 tiêu cực, 6 tích cực)
  reports/tables/b5_teencode_hits.csv         Teencode nào xuất hiện nhiều nhất trong dữ liệu
  reports/tables/b5_unknown_short_tokens.csv  Từ ngắn hay gặp chưa có trong từ điển (để bổ sung)
  reports/tables/b5_top_ngrams.csv            Top unigram/bigram mỗi nhãn
  reports/figures/b5_01_top_unigrams.png, b5_02_top_bigrams.png
  reports/b5_stage_trace.md                   Minh họa 1 câu đi qua 7 giai đoạn
"""
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (CLEAN_FILE, FIGURES, PREPROCESSED_FILE, RANDOM_STATE,  # noqa: E402
                        REPORTS, TABLES)
from src.resources import TEENCODE  # noqa: E402
from src.text_preprocessor import SEGMENTER, preprocess, trace  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False})
STAT_NAMES = {
    "g1_pii": "G1 – Số PII còn sót được che thêm",
    "g2_nfc_fixed_docs": "G2 – Số review được sửa bảng mã Unicode (NFC)",
    "g2_tone_fixed": "G2 – Số lần chuẩn hóa vị trí dấu thanh (hoà→hòa)",
    "g3_url": "G3 – Số URL bị xóa",
    "g3_emoji": "G3 – Số emoji/emoticon chuyển thành token cảm xúc",
    "g3_elongation": "G3 – Số từ kéo dài được rút gọn (chánnn→chán)",
    "g3_money": "G3 – Số lần nhắc số tiền chuẩn hóa thành toktien (70k, 2tr)",
    "g4_teencode": "G4 – Số lần thay teencode/viết tắt",
    "g5_compound_words": "G5 – Số từ ghép được nối (đăng ký→đăng_ký)",
    "g6_negation": "G6 – Số cụm phủ định được gộp (không_tốt)",
    "g7_stopwords": "G7 – Số từ dừng bị loại",
}


VOWELS_ALL = set("aăâeêioôơuưyàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ")


def looks_like_abbreviation(w: str) -> bool:
    """Từ nghi là viết tắt/teencode: chưa có trong từ điển và KHÔNG có nguyên âm nào
    (vd 'ck', 'ntn', 'đt', 'bn'). Âm tiết tiếng Việt chuẩn luôn có nguyên âm, nên
    từ không nguyên âm gần như chắc chắn là viết tắt -> ít báo nhầm."""
    if not w.isalpha() or w in TEENCODE or len(w) > 5:
        return False
    return not any(ch in VOWELS_ALL for ch in w)


def tokens_raw(s: str) -> list[str]:
    return str(s).lower().split()


def top_ngrams(texts, n=1, k=20):
    c = Counter()
    for t in texts:
        toks = t.split()
        c.update(toks if n == 1 else [" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)])
    return c.most_common(k)


def plot_ngrams(df, n, fname, title):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    rows = []
    for ax, (lab, col) in zip(axes, [("Tiêu cực", "#d9534f"), ("Tích cực", "#2e9e5b")]):
        top = top_ngrams(df.loc[df.label_name == lab, "clean_text"], n=n)
        rows += [{"nhan": lab, "n": n, "ngram": w, "tan_suat": f} for w, f in top]
        if top:
            w, f = zip(*top)
            ax.barh(list(w)[::-1], list(f)[::-1], color=col)
        ax.set_title(f"{title} – {lab}")
        ax.set_xlabel("Tần suất")
    fig.tight_layout()
    fig.savefig(FIGURES / fname, dpi=150)
    plt.close(fig)
    return rows


def main():
    if SEGMENTER == "none":
        print("!" * 70 + "\n! CẢNH BÁO: chưa cài pyvi/underthesea -> KHÔNG tách từ ghép.\n"
              "! Chạy: pip install pyvi   rồi chạy lại bước này.\n" + "!" * 70)
    print(f"[*] Bộ tách từ: {SEGMENTER}")
    df = pd.read_csv(CLEAN_FILE)
    print(f"[*] Đọc {len(df):,} review từ {CLEAN_FILE.name}")

    stats, hits = {}, Counter()
    t0 = time.time()
    df["clean_text"] = [preprocess(t, stats, hits) for t in df["text"]]
    secs = time.time() - t0
    print(f"[v] Tiền xử lý xong trong {secs:.1f}s")

    # Review rỗng sau tiền xử lý (vd chỉ có "ok nha ad") -> bỏ, ghi lại số lượng
    empty = df["clean_text"].str.strip() == ""
    n_empty = int(empty.sum())
    df = df[~empty].reset_index(drop=True)
    df["n_tokens"] = df["clean_text"].str.split().str.len()

    # ---------- Bảng thống kê trước/sau ----------
    raw_tok = df["text"].map(tokens_raw)
    clean_tok = df["clean_text"].str.split()
    vocab_raw = {w for ts in raw_tok for w in ts}
    vocab_clean = {w for ts in clean_tok for w in ts}
    once_raw = sum(1 for c in Counter(w for ts in raw_tok for w in ts).values() if c == 1)
    once_clean = sum(1 for c in Counter(w for ts in clean_tok for w in ts).values() if c == 1)
    rows = [
        ("Kích thước từ vựng (số từ khác nhau)", len(vocab_raw), len(vocab_clean)),
        ("Số từ chỉ xuất hiện 1 lần (nhiễu, lỗi gõ)", once_raw, once_clean),
        ("Số token trung bình / review", round(raw_tok.str.len().mean(), 2),
         round(clean_tok.str.len().mean(), 2)),
        ("Tổng số token", int(raw_tok.str.len().sum()), int(clean_tok.str.len().sum())),
    ]
    comp = pd.DataFrame(rows, columns=["chi_so", "truoc_tien_xu_ly", "sau_tien_xu_ly"],
                        dtype=object)  # object: giữ số nguyên không bị in thành 14156.00
    comp["thay_doi_%"] = [round((b - a) / a * 100, 1) for a, b in
                          zip(comp.truoc_tien_xu_ly, comp.sau_tien_xu_ly)]
    stage = pd.DataFrame([(STAT_NAMES[k], stats.get(k, 0)) for k in STAT_NAMES],
                         columns=["chi_so", "so_lan"], dtype=object)
    stage.loc[len(stage)] = ["Số review rỗng sau tiền xử lý (bị loại)", n_empty]
    stage.loc[len(stage)] = [f"Thời gian xử lý (giây) – bộ tách từ: {SEGMENTER}", round(secs, 1)]
    with open(TABLES / "b5_preprocessing_stats.csv", "w", encoding="utf-8-sig") as f:
        comp.to_csv(f, index=False)
        f.write("\n")
        stage.to_csv(f, index=False)

    # ---------- Teencode thực tế + từ ngắn nghi là viết tắt ----------
    pd.DataFrame(hits.most_common(), columns=["thay_the", "so_lan"]) \
      .to_csv(TABLES / "b5_teencode_hits.csv", index=False, encoding="utf-8-sig")
    short = Counter(w for ts in raw_tok for w in ts if looks_like_abbreviation(w))
    pd.DataFrame(short.most_common(150), columns=["tu", "so_lan"]) \
      .to_csv(TABLES / "b5_unknown_short_tokens.csv", index=False, encoding="utf-8-sig")

    # ---------- 12 mẫu trước/sau ----------
    cand = df[(df.text.str.split().str.len().between(6, 35))]
    samples = pd.concat([g.sample(min(6, len(g)), random_state=RANDOM_STATE)
                         for _, g in cand.groupby("label_name")])
    samples[["app_name", "rating", "label", "text", "clean_text"]] \
        .to_csv(TABLES / "b5_before_after_samples.csv", index=False, encoding="utf-8-sig")

    # ---------- Top n-gram ----------
    ng = plot_ngrams(df, 1, "b5_01_top_unigrams.png", "Top 20 từ")
    ng += plot_ngrams(df, 2, "b5_02_top_bigrams.png", "Top 20 cụm 2 từ")
    pd.DataFrame(ng).to_csv(TABLES / "b5_top_ngrams.csv", index=False, encoding="utf-8-sig")

    # ---------- Minh họa từng giai đoạn ----------
    demo = cand.sort_values("thumbs_up", ascending=False)["text"].head(3).tolist()
    L = [f"# Minh họa pipeline tiền xử lý (bộ tách từ: {SEGMENTER})\n"]
    for i, t in enumerate(demo, 1):
        L += [f"## Ví dụ {i}\n", "| Giai đoạn | Kết quả |", "|---|---|"]
        L += [f"| {name} | {txt.replace('|', '/')} |" for name, txt in trace(t)]
        L.append("")
    (REPORTS / "b5_stage_trace.md").write_text("\n".join(L), encoding="utf-8")

    keep = ["review_id", "app_name", "platform", "rating", "label", "label_name",
            "thumbs_up", "review_date", "text", "clean_text", "n_tokens"]
    df[keep].to_csv(PREPROCESSED_FILE, index=False, encoding="utf-8-sig")

    print("\n" + comp.to_string(index=False) + "\n\n" + stage.to_string(index=False))
    print(f"\n[v] Đã lưu {len(df):,} review -> {PREPROCESSED_FILE}")
    print("[i] Xem thêm: reports/tables/b5_*.csv, reports/b5_stage_trace.md")


if __name__ == "__main__":
    main()
