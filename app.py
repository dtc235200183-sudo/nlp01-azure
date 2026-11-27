# -*- coding: utf-8 -*-
"""DEMO – Phân tích cảm xúc review app nhà mạng (rubric tiêu chí 5: ứng dụng Demo thực tế).

Chạy:  streamlit run app.py        (cần chạy step6_train.py trước để có mô hình)

Hai chế độ:
  1) Nhập 1 review -> nhãn dự đoán, độ tin cậy, văn bản sau tiền xử lý, và
     những từ trong câu đã "kéo" mô hình về phía Tích cực / Tiêu cực (giải thích).
  2) Tải file CSV nhiều review -> dự đoán hàng loạt, thống kê, tải kết quả về.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # để joblib nạp được lớp VietnameseTextPreprocessor trong src/
from src.config import BEST_MODEL_FILE, LABEL_NAMES, MODELS_DIR  # noqa: E402

st.set_page_config(page_title="Cảm xúc review app nhà mạng", page_icon="📶")


@st.cache_resource  # nạp mô hình 1 lần
def load():
    meta = json.loads((MODELS_DIR / "model_meta.json").read_text(encoding="utf-8"))
    return joblib.load(BEST_MODEL_FILE), meta


def positive_score(pipe, texts) -> np.ndarray:
    """Điểm 0–1 cho lớp Tích cực. SVC không có xác suất -> dùng hàm sigmoid của khoảng cách."""
    if hasattr(pipe.named_steps["clf"], "predict_proba"):
        return pipe.predict_proba(texts)[:, 1]
    return 1 / (1 + np.exp(-pipe.decision_function(texts)))


def explain(pipe, text: str, k: int = 6) -> pd.DataFrame:
    """Đóng góp của từng từ = giá trị TF-IDF trong câu × trọng số của từ đó trong mô hình."""
    clean = pipe.named_steps["prep"].transform([text])
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    x = vec.transform(clean)
    w = clf.coef_[0] if hasattr(clf, "coef_") else clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    names = vec.get_feature_names_out()
    idx = x.nonzero()[1]
    contrib = pd.DataFrame({"từ / cụm từ": names[idx], "đóng góp": x.toarray()[0, idx] * w[idx]})
    return contrib.reindex(contrib["đóng góp"].abs().sort_values(ascending=False).index).head(k)


if not BEST_MODEL_FILE.exists():
    st.error("Chưa có mô hình. Hãy chạy: python src/step6_train.py")
    st.stop()

pipe, meta = load()
st.title("📶 Phân tích cảm xúc review ứng dụng nhà mạng")
st.caption(f"Mô hình: **{meta['best_model']}** · Macro F1 trên tập test: "
           f"**{meta['test_metrics']['test_macro_f1']}** · huấn luyện trên {meta['n_train']:,} review")

tab1, tab2 = st.tabs(["✍️ Một review", "📄 Nhiều review (CSV)"])

with tab1:
    txt = st.text_area("Nhập nội dung review:",
                       "App dùng ok nhưng hay bị trừ tiền data vô lý, gọi tổng đài ko ai nghe")
    if st.button("Phân tích", type="primary") and txt.strip():
        p = float(positive_score(pipe, [txt])[0])
        lab = int(p >= 0.5)
        (st.success if lab == 1 else st.error)(
            f"**{LABEL_NAMES[lab]}** – độ tin cậy {max(p, 1 - p):.0%}")
        st.progress(p, text=f"Điểm Tích cực: {p:.2f}")
        st.markdown("**Từ ảnh hưởng nhiều nhất** (dương → Tích cực, âm → Tiêu cực):")
        st.dataframe(explain(pipe, txt), hide_index=True, use_container_width=True)
        with st.expander("Văn bản sau tiền xử lý (mô hình 'nhìn thấy' gì?)"):
            st.code(pipe.named_steps["prep"].transform([txt])[0])

with tab2:
    up = st.file_uploader("Chọn file CSV có 1 cột chứa review", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        # Tự chọn sẵn cột chữ có nội dung dài nhất (thường là cột review), người dùng vẫn đổi được
        text_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
        default = (max(text_cols, key=lambda c: df[c].astype(str).str.len().mean())
                   if text_cols else df.columns[0])
        col = st.selectbox("Cột chứa nội dung review", df.columns,
                           index=list(df.columns).index(default))
        texts = df[col].fillna("").astype(str)
        df["diem_tich_cuc"] = positive_score(pipe, texts).round(3)
        df["du_doan"] = (df["diem_tich_cuc"] >= 0.5).astype(int).map(LABEL_NAMES)
        c1, c2 = st.columns(2)
        c1.metric("Tiêu cực", int((df.du_doan == LABEL_NAMES[0]).sum()))
        c2.metric("Tích cực", int((df.du_doan == LABEL_NAMES[1]).sum()))
        st.dataframe(df[[col, "du_doan", "diem_tich_cuc"]].head(300), use_container_width=True)
        st.download_button("⬇️ Tải kết quả", df.to_csv(index=False).encode("utf-8-sig"),
                           "ket_qua_du_doan.csv", "text/csv")