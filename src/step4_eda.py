# -*- coding: utf-8 -*-
"""BƯỚC 4 – PHÂN TÍCH KHÁM PHÁ DỮ LIỆU (EDA) trên dữ liệu đã làm sạch.

Chạy: python src/step4_eda.py

Mọi con số trong file tóm tắt đều do code tính ra từ dữ liệu thật -> chép vào
báo cáo không sợ sai lệch (khác Nhóm 12: số liệu trong báo cáo không khớp dữ liệu).

Đầu ra:
  reports/figures/b4_01_rating_distribution.png  Phân bố số sao theo nền tảng
  reports/figures/b4_02_label_by_app.png         Tỉ lệ Tích cực/Tiêu cực theo từng app
  reports/figures/b4_03_length_by_label.png      Độ dài review theo nhãn
  reports/figures/b4_04_reviews_over_time.png    Số review theo tháng
  reports/tables/b4_*.csv                        Bảng số liệu tương ứng
  reports/b4_eda_summary.md                      Tóm tắt số liệu + gợi ý nhận xét
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CLEAN_FILE, FIGURES, NEUTRAL_FILE, REPORTS, TABLES  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False})
C_NEG, C_POS, C_NEU = "#d9534f", "#2e9e5b", "#9e9e9e"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=150)
    plt.close(fig)


def main():
    df = pd.read_csv(CLEAN_FILE)
    neu = pd.read_csv(NEUTRAL_FILE)
    full = pd.concat([df, neu], ignore_index=True)  # đủ 1–5★ cho biểu đồ số sao
    df["n_words"] = df["text"].str.split().str.len()
    df["n_chars"] = df["text"].str.len()
    S = {}  # các số liệu chính để viết tóm tắt

    # ---------- 1. Phân bố số sao ----------
    rating_tab = full.pivot_table(index="rating", columns="platform", values="review_id",
                                  aggfunc="count", fill_value=0)
    rating_tab["Tổng"] = rating_tab.sum(axis=1)
    rating_tab["Tỉ lệ (%)"] = (rating_tab["Tổng"] / rating_tab["Tổng"].sum() * 100).round(1)
    rating_tab.to_csv(TABLES / "b4_rating_distribution.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7, 4))
    plats = [c for c in rating_tab.columns if c not in ("Tổng", "Tỉ lệ (%)")]
    bottom = 0
    for p, col in zip(plats, ["#4c78a8", "#f58518"]):
        ax.bar(rating_tab.index, rating_tab[p], bottom=bottom, label=p, color=col)
        bottom = bottom + rating_tab[p]
    for x, t in zip(rating_tab.index, rating_tab["Tổng"]):
        ax.text(x, t, f"{t:,}", ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("Số sao")
    ax.set_ylabel("Số review")
    ax.set_title("Phân bố số sao theo nền tảng")
    ax.legend()
    save(fig, "b4_01_rating_distribution.png")

    # ---------- 2. Nhãn theo app ----------
    lab_app = pd.crosstab(df["app_name"], df["label_name"])
    lab_app_pct = (lab_app.div(lab_app.sum(axis=1), axis=0) * 100).round(1)
    out = lab_app.join(lab_app_pct, rsuffix=" (%)")
    out["Tổng"] = lab_app.sum(axis=1)
    out.to_csv(TABLES / "b4_label_by_app.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    neg = lab_app_pct.get("Tiêu cực", 0)
    pos = lab_app_pct.get("Tích cực", 0)
    ax.barh(lab_app_pct.index, neg, color=C_NEG, label="Tiêu cực")
    ax.barh(lab_app_pct.index, pos, left=neg, color=C_POS, label="Tích cực")
    for i, (n, p) in enumerate(zip(neg, pos)):
        ax.text(n / 2, i, f"{n:.1f}%", ha="center", va="center", color="white", fontsize=9)
        ax.text(n + p / 2, i, f"{p:.1f}%", ha="center", va="center", color="white", fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("%")
    ax.set_title("Tỉ lệ nhãn cảm xúc theo từng ứng dụng")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "b4_02_label_by_app.png")

    counts = df["label_name"].value_counts()
    S["n_total"], S["label_counts"] = len(df), counts.to_dict()
    S["imbalance"] = round(counts.max() / counts.min(), 2)

    # ---------- 3. Độ dài review ----------
    len_stats = (df.groupby(["app_name", "label_name"])["n_words"]
                 .agg(["count", "mean", "std", "median", "min", "max"]).round(1))
    len_stats["mean_chars"] = df.groupby(["app_name", "label_name"])["n_chars"].mean().round(1)
    len_stats.to_csv(TABLES / "b4_length_stats.csv", encoding="utf-8-sig")
    by_label = df.groupby("label_name")["n_words"].agg(["mean", "median"]).round(1)
    S["len_by_label"] = by_label.to_dict("index")
    S["short_reviews_pct"] = round((df["n_words"] <= 3).mean() * 100, 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    clip = df["n_words"].quantile(0.98)
    for name, col in [("Tiêu cực", C_NEG), ("Tích cực", C_POS)]:
        axes[0].hist(df.loc[df.label_name == name, "n_words"].clip(upper=clip), bins=40,
                     alpha=0.6, color=col, label=name)
    axes[0].set_xlabel("Số từ (cắt ở phân vị 98%)")
    axes[0].set_ylabel("Số review")
    axes[0].set_title("Phân bố độ dài review theo nhãn")
    axes[0].legend()
    apps = sorted(df["app_name"].unique())
    data, labels, colors = [], [], []
    for a in apps:
        for name, col in [("Tiêu cực", C_NEG), ("Tích cực", C_POS)]:
            data.append(df.loc[(df.app_name == a) & (df.label_name == name), "n_words"])
            labels.append(f"{a}\n{name}")
            colors.append(col)
    bp = axes[1].boxplot(data, patch_artist=True, showfliers=False)
    axes[1].set_xticks(range(1, len(labels) + 1), labels, fontsize=7, rotation=45, ha="right")
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.6)
    axes[1].set_ylabel("Số từ")
    axes[1].set_title("Độ dài review theo app và nhãn (bỏ ngoại lai)")
    save(fig, "b4_03_length_by_label.png")

    # ---------- 4. Theo thời gian ----------
    df["review_date"] = (pd.to_datetime(df["review_date"], errors="coerce", utc=True)
                         .dt.tz_localize(None))  # bỏ múi giờ để gom theo tháng
    S["date_min"] = str(df["review_date"].min())[:10]
    S["date_max"] = str(df["review_date"].max())[:10]
    recent = df[df["review_date"] >= df["review_date"].max() - pd.DateOffset(years=3)]
    monthly = (recent.groupby([recent["review_date"].dt.to_period("M"), "label_name"])
               .size().unstack(fill_value=0))
    monthly.to_csv(TABLES / "b4_monthly_counts.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(11, 4))
    x = monthly.index.to_timestamp()
    for name, col in [("Tiêu cực", C_NEG), ("Tích cực", C_POS)]:
        if name in monthly:
            ax.plot(x, monthly[name], color=col, label=name, marker="o", ms=3)
    ax.set_title("Số review theo tháng (3 năm gần nhất)")
    ax.set_ylabel("Số review")
    ax.legend()
    save(fig, "b4_04_reviews_over_time.png")

    # ---------- 5. Lượt "hữu ích" (thumbs up) theo nhãn ----------
    thumbs = df.groupby("label_name")["thumbs_up"].agg(["mean", "median", "max"]).round(2)
    thumbs.to_csv(TABLES / "b4_thumbs_up_by_label.csv", encoding="utf-8-sig")
    S["thumbs"] = thumbs.to_dict("index")

    write_summary(S, rating_tab, out, len_stats)
    print((REPORTS / "b4_eda_summary.md").read_text(encoding="utf-8"))


def write_summary(S, rating_tab, label_app, len_stats):
    neg_len = S["len_by_label"].get("Tiêu cực", {}).get("mean", 0)
    pos_len = S["len_by_label"].get("Tích cực", {}).get("mean", 0)
    ratio = round(neg_len / pos_len, 2) if pos_len else None
    L = [
        "# Tóm tắt EDA – Bước 4\n",
        f"- Tổng số review 2 lớp: **{S['n_total']:,}**; phân bố: {S['label_counts']}",
        f"- Tỉ lệ lớp lớn / lớp nhỏ: **{S['imbalance']}**",
        f"- Khoảng thời gian: {S['date_min']} → {S['date_max']}",
        f"- Độ dài trung bình: Tiêu cực {neg_len} từ, Tích cực {pos_len} từ "
        f"(gấp **{ratio}** lần)",
        f"- Review rất ngắn (≤ 3 từ): **{S['short_reviews_pct']}%**",
        f"- Lượt 'hữu ích' trung bình: {S['thumbs']}\n",
        "## Phân bố số sao\n", rating_tab.to_markdown(), "\n",
        "## Nhãn theo app\n", label_app.to_markdown(), "\n",
        "## Độ dài theo app × nhãn (số từ)\n", len_stats.to_markdown(), "\n",
        "## Gợi ý nhận xét (tự kiểm tra lại với biểu đồ trước khi viết)\n",
        "- Nếu tỉ lệ lệch > 1.5: cần `class_weight='balanced'` và dùng Macro F1 thay vì chỉ Accuracy.",
        "- Review tiêu cực thường dài hơn: người dùng mô tả sự cố (trừ tiền, mất sóng, "
        "không đăng nhập...). Review tích cực ngắn, nhiều câu chỉ 1–3 từ ('tốt', 'ok').",
        "- Lưu ý: Google Play được thu thập phân tầng theo số sao -> tỉ lệ nhãn KHÔNG đại diện "
        "cho tỉ lệ thật trên store; App Store lấy 500 review mới nhất -> gần với thực tế hơn.",
        "- So sánh giữa các app: app nào tỉ lệ tiêu cực cao hơn? Đọc vài review để tìm nguyên nhân.",
        "- ⚠ Biểu đồ theo tháng: Google Play lấy 600 review MỚI NHẤT mỗi mức sao. 1–2★ có rất nhiều "
        "review nên 600 review mới nhất dồn vào vài tháng gần đây; 4–5★ ít hơn nên trải dài nhiều năm. "
        "=> Đỉnh tiêu cực ở các tháng gần nhất PHẦN LỚN do cách lấy mẫu, không được kết luận là "
        "'có sự cố' nếu chưa đọc nội dung review của tháng đó.",
    ]
    (REPORTS / "b4_eda_summary.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
