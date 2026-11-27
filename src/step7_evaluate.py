# -*- coding: utf-8 -*-
"""BƯỚC 7 – ĐÁNH GIÁ CHI TIẾT, PHÂN TÍCH LỖI VÀ MỞ RỘNG.

Chạy: python src/step7_evaluate.py      (sau khi đã chạy step6_train.py)

  7.1 Ma trận nhầm lẫn (confusion matrix) cho cả 3 mô hình đã tinh chỉnh.
  7.2 Báo cáo phân loại (precision / recall / F1 từng lớp) của mô hình tốt nhất.
  7.3 Đặc trưng quan trọng nhất của mỗi lớp -> mô hình "nhìn" vào từ nào?
  7.4 Phân tích lỗi (Error Analysis):
        - danh sách câu đoán sai, xếp theo mức độ mô hình "tự tin" (sai mà tự tin
          nhất thường là do NHÃN bị nhiễu hoặc câu mỉa mai);
        - tỉ lệ lỗi theo app và theo độ dài câu -> mô hình yếu ở đâu?
  7.5 Mở rộng: mô hình nhìn các review 3★ (bị loại khỏi huấn luyện) thế nào?
  7.6 Mở rộng: LDA tìm chủ đề người dùng phàn nàn (theo gợi ý của đề tài).

Đầu ra: reports/figures/b7_*.png, reports/tables/b7_*.csv, reports/b7_evaluation_summary.md
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import LatentDirichletAllocation  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (ALL_MODELS_FILE, BEST_MODEL_FILE, FIGURES, LABEL_NAMES,  # noqa: E402
                        MODELS_DIR, NEUTRAL_FILE, PREPROCESSED_FILE, RANDOM_STATE, REPORTS,
                        SPLIT_FILE, TABLES)
from src.resources import STOPWORDS  # noqa: E402
from src.text_preprocessor import preprocess  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False})
NAMES = [LABEL_NAMES[0], LABEL_NAMES[1]]


def confidence(pipe, X) -> np.ndarray:
    """Mức tự tin của dự đoán: xác suất (NB, LR) hoặc |khoảng cách tới siêu phẳng| (SVC)."""
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        return pipe.predict_proba(X).max(axis=1)
    return np.abs(pipe.decision_function(X))


def plot_confusions(models: dict, X, y):
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4.3))
    axes = np.atleast_1d(axes)
    for ax, (name, m) in zip(axes, models.items()):
        cm = confusion_matrix(y, m.predict(X), labels=[0, 1])
        pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.1%})", ha="center", va="center",
                        color="white" if pct[i, j] > 0.5 else "black", fontsize=11)
        ax.set_xticks([0, 1], NAMES)
        ax.set_yticks([0, 1], NAMES)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thực tế")
        ax.set_title(name)
    fig.suptitle("Ma trận nhầm lẫn trên tập Test (số lượng và % theo hàng)")
    fig.tight_layout()
    fig.savefig(FIGURES / "b7_01_confusion_matrices.png", dpi=150)
    plt.close(fig)


def top_features(pipe, n=20) -> pd.DataFrame:
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    names = np.array(vec.get_feature_names_out())
    if hasattr(clf, "coef_"):  # LR, SVC: trọng số dương -> Tích cực, âm -> Tiêu cực
        w = clf.coef_[0]
    else:  # NB: chênh lệch log-xác suất của từ giữa 2 lớp
        w = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    order = np.argsort(w)
    rows = [{"nhan": NAMES[0], "dac_trung": names[i], "trong_so": round(float(w[i]), 3)}
            for i in order[:n]]
    rows += [{"nhan": NAMES[1], "dac_trung": names[i], "trong_so": round(float(w[i]), 3)}
             for i in order[::-1][:n]]
    return pd.DataFrame(rows)


def plot_features(ft: pd.DataFrame, title: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, lab, col in zip(axes, NAMES, ["#d9534f", "#2e9e5b"]):
        d = ft[ft.nhan == lab]
        ax.barh(d.dac_trung[::-1], d.trong_so.abs()[::-1], color=col)
        ax.set_title(f"Đặc trưng đẩy về {lab}")
        ax.set_xlabel("|trọng số|")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(FIGURES / "b7_02_top_features.png", dpi=150)
    plt.close(fig)


def length_bucket(n: int) -> str:
    return "1–3 từ" if n <= 3 else "4–10 từ" if n <= 10 else "11–30 từ" if n <= 30 else "> 30 từ"


def main():
    df = pd.read_csv(PREPROCESSED_FILE).dropna(subset=["clean_text"])
    split = pd.read_csv(SPLIT_FILE)
    te = df.merge(split[split.split == "test"], on="review_id")
    models = joblib.load(ALL_MODELS_FILE)
    meta = json.loads((MODELS_DIR / "model_meta.json").read_text(encoding="utf-8"))
    best_name = meta["best_model"]
    best = models[best_name]
    if not meta.get("use_negation", True):  # dùng đúng cấu hình tiền xử lý đã chọn ở Bước 6
        te["clean_text"] = te["text"].map(lambda s: preprocess(s, use_negation=False))
    X, y = te["clean_text"], te["label"].values
    print(f"[*] Tập test: {len(te):,} review | mô hình tốt nhất: {best_name}")

    # 7.1
    plot_confusions(models, X, y)

    # 7.2
    pred = best.predict(X)
    rep = classification_report(y, pred, target_names=NAMES, digits=4, output_dict=True)
    rep_df = pd.DataFrame(rep).T.round(4)
    rep_df.to_csv(TABLES / "b7_classification_report.csv", encoding="utf-8-sig")
    cm = confusion_matrix(y, pred, labels=[0, 1])
    print(classification_report(y, pred, target_names=NAMES, digits=4))

    # 7.3
    ft = top_features(best)
    ft.to_csv(TABLES / "b7_top_features.csv", index=False, encoding="utf-8-sig")
    plot_features(ft, f"20 đặc trưng quan trọng nhất mỗi lớp – {best_name}")

    # 7.4 Error analysis
    te = te.assign(du_doan=pred, tu_tin=np.round(confidence(best, X), 3),
                   dung=(pred == y), nhom_do_dai=te["n_tokens"].map(length_bucket))
    wrong = te[~te.dung].sort_values("tu_tin", ascending=False)
    wrong = wrong.assign(thuc_te=wrong.label.map(LABEL_NAMES), du_doan=wrong.du_doan.map(LABEL_NAMES),
                         loai_loi="")  # cột trống để nhóm tự ghi: mỉa mai / nhãn sai / khen-chê lẫn...
    wrong[["app_name", "rating", "thuc_te", "du_doan", "tu_tin", "text", "clean_text", "loai_loi"]] \
        .to_csv(TABLES / "b7_error_analysis.csv", index=False, encoding="utf-8-sig")
    by_app = te.groupby("app_name")["dung"].agg(so_review="size", ti_le_dung="mean")
    by_app["ti_le_loi_%"] = ((1 - by_app.ti_le_dung) * 100).round(1)
    by_len = te.groupby("nhom_do_dai")["dung"].agg(so_review="size", ti_le_dung="mean") \
        .reindex(["1–3 từ", "4–10 từ", "11–30 từ", "> 30 từ"])
    by_len["ti_le_loi_%"] = ((1 - by_len.ti_le_dung) * 100).round(1)
    by_star = te.groupby("rating")["dung"].agg(so_review="size", ti_le_dung="mean")
    by_star["ti_le_loi_%"] = ((1 - by_star.ti_le_dung) * 100).round(1)
    for t, name in [(by_app, "app"), (by_len, "length"), (by_star, "rating")]:
        t.drop(columns="ti_le_dung").to_csv(TABLES / f"b7_error_by_{name}.csv", encoding="utf-8-sig")

    # 7.5 Review 3★
    neu = pd.read_csv(NEUTRAL_FILE)
    full = joblib.load(BEST_MODEL_FILE)
    neu["du_doan"] = pd.Series(full.predict(neu["text"].astype(str))).map(LABEL_NAMES).values
    neu_dist = neu["du_doan"].value_counts(normalize=True).mul(100).round(1)
    neu[["app_name", "text", "du_doan"]].sample(min(30, len(neu)), random_state=RANDOM_STATE) \
        .to_csv(TABLES / "b7_3star_samples.csv", index=False, encoding="utf-8-sig")

    # 7.6 LDA chủ đề phàn nàn
    neg = df[df.label == 0]["clean_text"]
    cv = CountVectorizer(token_pattern=r"\S+", min_df=5, max_df=0.5,
                         stop_words=list(STOPWORDS | {"emoneg", "emopos", "được", "có", "gì"}))
    Xn = cv.fit_transform(neg)
    lda = LatentDirichletAllocation(n_components=6, random_state=RANDOM_STATE, max_iter=30)
    lda.fit(Xn)
    words = cv.get_feature_names_out()
    doc_topic = lda.transform(Xn).argmax(axis=1)
    topics = pd.DataFrame([{"chu_de": k + 1,
                            "so_review": int((doc_topic == k).sum()),
                            "tu_khoa": ", ".join(words[i] for i in comp.argsort()[::-1][:12]),
                            "ten_chu_de_(nhom_tu_dat)": ""}
                           for k, comp in enumerate(lda.components_)])
    topics.to_csv(TABLES / "b7_lda_topics_negative.csv", index=False, encoding="utf-8-sig")

    # ---------- Tóm tắt ----------
    L = [f"# Đánh giá mô hình – Bước 7\n",
         f"- Mô hình tốt nhất (theo CV): **{best_name}**",
         f"- Tập test: {len(te):,} review | Macro F1 = **{rep['macro avg']['f1-score']:.4f}** | "
         f"Accuracy = **{rep['accuracy']:.4f}**",
         f"- Ma trận nhầm lẫn: Tiêu cực đúng {cm[0, 0]}, Tiêu cực→Tích cực {cm[0, 1]}, "
         f"Tích cực→Tiêu cực {cm[1, 0]}, Tích cực đúng {cm[1, 1]}",
         f"- Số câu đoán sai: {len(wrong)} (xem b7_error_analysis.csv)\n",
         "## Báo cáo phân loại\n", rep_df.to_markdown(), "\n",
         "## Tỉ lệ lỗi theo app\n", by_app.drop(columns="ti_le_dung").to_markdown(), "\n",
         "## Tỉ lệ lỗi theo độ dài câu\n", by_len.drop(columns="ti_le_dung").to_markdown(), "\n",
         "## Tỉ lệ lỗi theo số sao\n", by_star.drop(columns="ti_le_dung").to_markdown(), "\n",
         "## 10 câu sai mà mô hình tự tin nhất\n",
         wrong.head(10)[["app_name", "rating", "thuc_te", "du_doan", "tu_tin", "text"]]
         .to_markdown(index=False), "\n",
         f"## Review 3★ (không dùng để huấn luyện) được mô hình xếp vào\n",
         neu_dist.rename("%").to_markdown(), "\n",
         "## LDA – chủ đề trong review tiêu cực\n", topics.to_markdown(index=False), "\n",
         "## Việc nhóm cần làm\n",
         "- Mở b7_error_analysis.csv, đọc ~50 câu đầu, điền cột `loai_loi` "
         "(mỉa mai / nhãn sai so với nội dung / vừa khen vừa chê / quá ngắn / teencode lạ...).",
         "- Đặt tên cho 6 chủ đề LDA dựa trên từ khóa (vd: 'Đăng ký – hủy gói cước', 'Lỗi đăng nhập/OTP').",
         ]
    (REPORTS / "b7_evaluation_summary.md").write_text("\n".join(L), encoding="utf-8")
    print((REPORTS / "b7_evaluation_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
