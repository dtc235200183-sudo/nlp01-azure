# -*- coding: utf-8 -*-
"""BƯỚC 6 – VECTOR HÓA TF-IDF VÀ HUẤN LUYỆN MÔ HÌNH.

Chạy: python src/step6_train.py          (khoảng 1–3 phút)

Quy trình và lý do:
  6.1 Chia dữ liệu 80% train / 20% test, PHÂN TẦNG theo nhãn (stratify) để tỉ lệ
      Tiêu cực/Tích cực ở 2 tập giống nhau. Tập test được "khóa kín": chỉ dùng
      đúng 1 lần ở cuối để báo cáo kết quả.
  6.2 Tinh chỉnh siêu tham số bằng GridSearchCV 5-fold TRÊN TẬP TRAIN, chấm theo
      Macro F1 (dữ liệu lệch 1,65 lần nên không dùng Accuracy làm thước đo chính).
      -> Không cần tách tập validation riêng: 5-fold CV chính là validation, và
         dùng được nhiều dữ liệu hơn so với chia 70/15/15.
  6.3 CHỐNG RÒ RỈ DỮ LIỆU: TfidfVectorizer nằm TRONG Pipeline, nên ở mỗi fold
      nó chỉ được fit() trên phần train của fold đó. Không bao giờ fit trên test.
  6.4 Baseline: TF-IDF unigram + Naive Bayes, tham số mặc định -> mốc để so sánh.
  6.5 Ba mô hình: Multinomial NB, Logistic Regression, LinearSVC.
      Thử class_weight='balanced' để xử lý lệch lớp.
  6.6 Chọn mô hình tốt nhất theo điểm CV (KHÔNG theo test – tránh "nhìn trộm").
  6.7 Ablation: có/không gộp phủ định (G6) – so sánh bằng 5-fold CV trên TRAIN
      (không dựa vào test) rồi dùng phương án tốt hơn cho mọi mô hình.
  6.8 Lưu pipeline hoàn chỉnh (tiền xử lý + TF-IDF + mô hình) ra .joblib:
      demo chỉ cần đưa câu GỐC vào là dự đoán được.

Đầu ra:
  models/sentiment_pipeline.joblib, models/all_tuned_models.joblib, models/model_meta.json
  data/processed/train_test_split.csv
  reports/tables/b6_model_comparison.csv, b6_ablation.csv, b6_best_params.csv
  reports/figures/b6_model_comparison.png
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,  # noqa: E402
                                     cross_val_score, train_test_split)
from sklearn.naive_bayes import MultinomialNB  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (ALL_MODELS_FILE, BEST_MODEL_FILE, CV_FOLDS, FIGURES,  # noqa: E402
                        LABEL_NAMES, MODELS_DIR, PREPROCESSED_FILE, RANDOM_STATE, SPLIT_FILE,
                        TABLES, TEST_SIZE)
from src.text_preprocessor import SEGMENTER, VietnameseTextPreprocessor, preprocess  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False})


def make_tfidf(**kw) -> TfidfVectorizer:
    """TF-IDF cho văn bản ĐÃ tiền xử lý.
    - token_pattern r"\\S+": giữ nguyên token như "không_được", "đăng_ký", "emoneg".
    - sublinear_tf: dùng 1 + log(tf) -> 1 từ lặp 10 lần không áp đảo cả câu.
    - min_df=2: bỏ từ chỉ xuất hiện ở 1 review (thường là lỗi gõ).
    - max_df=0.9: bỏ từ xuất hiện ở > 90% review (không phân biệt được lớp).
    """
    params = dict(token_pattern=r"\S+", lowercase=False, sublinear_tf=True,
                  ngram_range=(1, 2), min_df=2, max_df=0.9)
    params.update(kw)
    return TfidfVectorizer(**params)


def candidates() -> dict:
    ngram = [(1, 1), (1, 2), (1, 3)]
    return {
        "Naive Bayes": (
            Pipeline([("tfidf", make_tfidf()), ("clf", MultinomialNB())]),
            {"tfidf__ngram_range": ngram, "tfidf__min_df": [1, 2],
             "clf__alpha": [0.05, 0.1, 0.3, 0.5, 1.0]},
        ),
        "Logistic Regression": (
            Pipeline([("tfidf", make_tfidf()),
                      ("clf", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE))]),
            {"tfidf__ngram_range": ngram, "tfidf__min_df": [1, 2],
             "clf__C": [0.3, 1, 3, 10], "clf__class_weight": [None, "balanced"]},
        ),
        "Linear SVC": (
            Pipeline([("tfidf", make_tfidf()),
                      ("clf", LinearSVC(random_state=RANDOM_STATE))]),
            {"tfidf__ngram_range": ngram, "tfidf__min_df": [1, 2],
             "clf__C": [0.03, 0.1, 0.3, 1], "clf__class_weight": [None, "balanced"]},
        ),
    }


def evaluate(y_true, y_pred) -> dict:
    f1s = f1_score(y_true, y_pred, average=None, labels=[0, 1])
    return {"test_accuracy": round(accuracy_score(y_true, y_pred), 4),
            "test_macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
            "test_f1_tieu_cuc": round(float(f1s[0]), 4), "test_f1_tich_cuc": round(float(f1s[1]), 4)}


def main():
    print(f"[*] Bộ tách từ: {SEGMENTER}")
    df = pd.read_csv(PREPROCESSED_FILE).dropna(subset=["clean_text"])
    df = df[df["clean_text"].str.strip() != ""].reset_index(drop=True)
    print(f"[*] {len(df):,} review | phân bố: {df['label_name'].value_counts().to_dict()}")

    # ---------- 6.1 Chia dữ liệu ----------
    tr, te = train_test_split(df, test_size=TEST_SIZE, stratify=df["label"],
                              random_state=RANDOM_STATE)
    pd.concat([tr.assign(split="train"), te.assign(split="test")])[["review_id", "split"]] \
        .to_csv(SPLIT_FILE, index=False, encoding="utf-8-sig")
    split_tab = pd.DataFrame({"Train": tr["label_name"].value_counts(),
                              "Test": te["label_name"].value_counts()}).T
    split_tab["Tổng"] = split_tab.sum(axis=1)
    print("[split]\n" + split_tab.to_string())
    split_tab.to_csv(TABLES / "b6_split.csv", encoding="utf-8-sig")
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # ---------- 6.2b Chọn cấu hình tiền xử lý BẰNG CV TRÊN TRAIN ----------
    # Lần chạy đầu cho thấy gộp phủ định có thể KHÔNG giúp ích (vì TF-IDF bigram đã
    # tự bắt được cặp "không tốt"). Không được quyết định dựa vào tập test, nên so
    # sánh 2 phương án bằng 5-fold CV trên train với cùng 1 mô hình tham chiếu.
    print("[6.2b] So sánh có/không gộp phủ định bằng CV trên tập train...")
    text_variants = {
        True: (tr.clean_text, te.clean_text),
        False: (tr.text.map(lambda s: preprocess(s, use_negation=False)),
                te.text.map(lambda s: preprocess(s, use_negation=False))),
    }
    ref = Pipeline([("tfidf", make_tfidf(min_df=1)),
                    ("clf", LogisticRegression(C=3, class_weight="balanced", max_iter=3000,
                                               random_state=RANDOM_STATE))])
    abl_rows = []
    for neg, (xtr, xte) in text_variants.items():
        cv_f1 = cross_val_score(clone(ref), xtr, tr.label, cv=cv, scoring="f1_macro").mean()
        test_m = evaluate(te.label, clone(ref).fit(xtr, tr.label).predict(xte))
        abl_rows.append({"cau_hinh": "Có gộp phủ định (G6)" if neg else "Không gộp phủ định",
                         "use_negation": neg, "cv_macro_f1_train": round(float(cv_f1), 4),
                         **test_m})
    abl = pd.DataFrame(abl_rows)
    use_neg = bool(abl.sort_values("cv_macro_f1_train").iloc[-1]["use_negation"])
    abl["duoc_chon_theo_CV"] = abl["use_negation"] == use_neg
    abl.drop(columns="use_negation").to_csv(TABLES / "b6_ablation.csv", index=False,
                                            encoding="utf-8-sig")
    print(abl.drop(columns="use_negation").to_string(index=False))
    print(f"   -> Chọn: {'CÓ' if use_neg else 'KHÔNG'} gộp phủ định")
    X_tr, X_te = text_variants[use_neg]

    rows, tuned, params_rows = [], {}, []

    # ---------- 6.4 Baseline ----------
    t = time.time()
    base = Pipeline([("tfidf", make_tfidf(ngram_range=(1, 1), min_df=1, max_df=1.0)),
                     ("clf", MultinomialNB())]).fit(X_tr, tr.label)
    rows.append({"mo_hinh": "Baseline (NB mặc định, unigram)", "cv_macro_f1": None,
                 **evaluate(te.label, base.predict(X_te)),
                 "thoi_gian_s": round(time.time() - t, 1)})
    print(f"[baseline] {rows[-1]}")

    # ---------- 6.5 GridSearchCV ----------
    for name, (pipe, grid) in candidates().items():
        t = time.time()
        gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        gs.fit(X_tr, tr.label)
        tuned[name] = gs.best_estimator_
        rows.append({"mo_hinh": name, "cv_macro_f1": round(float(gs.best_score_), 4),
                     **evaluate(te.label, gs.best_estimator_.predict(X_te)),
                     "thoi_gian_s": round(time.time() - t, 1)})
        params_rows.append({"mo_hinh": name, "so_to_hop_thu": len(gs.cv_results_["params"]),
                            "tham_so_tot_nhat": json.dumps(gs.best_params_, default=str,
                                                           ensure_ascii=False)})
        print(f"[{name}] CV={gs.best_score_:.4f} | {rows[-1]} | {gs.best_params_}")

    res = pd.DataFrame(rows)
    res.to_csv(TABLES / "b6_model_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(params_rows).to_csv(TABLES / "b6_best_params.csv", index=False,
                                     encoding="utf-8-sig")
    plot_comparison(res)

    # ---------- 6.6 Chọn mô hình theo CV ----------
    best_name = res.dropna(subset=["cv_macro_f1"]).sort_values("cv_macro_f1").iloc[-1]["mo_hinh"]
    best = tuned[best_name]
    print(f"\n[best] {best_name} (chọn theo CV Macro F1)")

    m_yes = evaluate(te.label, best.predict(X_te))

    # ---------- 6.8 Lưu pipeline hoàn chỉnh ----------
    full = Pipeline([("prep", VietnameseTextPreprocessor(use_negation=use_neg)), *best.steps])
    joblib.dump(full, BEST_MODEL_FILE)
    joblib.dump(tuned, ALL_MODELS_FILE)
    meta = {"best_model": best_name, "segmenter": SEGMENTER, "labels": LABEL_NAMES,
            "use_negation": use_neg,
            "n_train": len(tr), "n_test": len(te), "test_metrics": m_yes,
            "vocab_size": len(best.named_steps["tfidf"].vocabulary_)}
    (MODELS_DIR / "model_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    demo = ["Mạng nhanh, app dễ dùng, nhân viên nhiệt tình",
            "ko đăng nhập dc, bị trừ tiền vô lý 😡",
            "App không tệ"]
    pred = joblib.load(BEST_MODEL_FILE).predict(demo)
    print("\n[test nhanh pipeline đã lưu]")
    for s, p in zip(demo, pred):
        print(f"   {LABEL_NAMES[int(p)]:9s} <- {s}")
    print("\n" + res.to_string(index=False))
    print(f"\n[v] Đã lưu mô hình -> {BEST_MODEL_FILE}")


def plot_comparison(res: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(res))
    w = 0.38
    for off, col, lab, color in [(-w / 2, "test_accuracy", "Accuracy", "#4c78a8"),
                                 (w / 2, "test_macro_f1", "Macro F1", "#f58518")]:
        ax.bar(x + off, res[col], w, label=lab, color=color)
        for xi, v in zip(x, res[col]):
            ax.text(xi + off, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    lo = max(0, min(res.test_accuracy.min(), res.test_macro_f1.min()) - 0.1)
    ax.set_ylim(lo, 1.0)
    ax.set_xticks(x, [m.replace(" (", "\n(") for m in res["mo_hinh"]], fontsize=8)
    ax.set_title("So sánh các mô hình trên tập Test")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "b6_model_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
