# -*- coding: utf-8 -*-
"""DEMO – Phân tích cảm xúc review app nhà mạng (triển khai trên Microsoft Azure App Service).

Chạy:  streamlit run app.py

Ba tab:
  1) Một review   -> nhãn dự đoán, độ tin cậy, các từ ảnh hưởng (giải thích), văn bản sau tiền xử lý.
  2) Nhiều review -> tải CSV, dự đoán hàng loạt, thống kê, lọc kết quả, tải file kết quả.
  3) Giới thiệu   -> mô hình, quy trình xử lý, hạ tầng cloud.
"""
import csv
import io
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

st.set_page_config(page_title="Cảm xúc review app nhà mạng", page_icon="📶", layout="wide")

# ----------------------------------------------------------------------------- giao diện (CSS)
NAVY, TEAL, RED, GREEN = "#13294B", "#12A4A0", "#D64545", "#2E9E5B"
st.markdown(f"""
<style>
.block-container {{ padding-top: 1.6rem; max-width: 1150px; }}
.hero {{ background: linear-gradient(120deg, {NAVY} 0%, #1d4d7a 55%, {TEAL} 100%);
        border-radius: 18px; padding: 26px 32px; color: white; margin-bottom: 18px; }}
.hero h1 {{ color: white; font-size: 2.05rem; margin: 0 0 6px 0; padding: 0; }}
.hero p {{ color: #dfeef5; margin: 0; font-size: 1.02rem; }}
.chips {{ margin-top: 14px; }}
.chip {{ display: inline-block; background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.28);
        border-radius: 999px; padding: 4px 12px; margin: 4px 6px 0 0; font-size: 0.85rem; color: white; }}
.result {{ border-radius: 16px; padding: 22px 26px; color: white; margin: 8px 0 14px 0; }}
.result .lab {{ font-size: 2rem; font-weight: 700; margin: 0; }}
.result .sub {{ font-size: 1rem; opacity: 0.92; margin: 4px 0 0 0; }}
.card {{ background: #F4F7FA; border: 1px solid #E3EAF1; border-radius: 14px; padding: 16px 18px; height: 100%; }}
.card h4 {{ margin: 0 0 6px 0; color: {NAVY}; font-size: 1.02rem; }}
.card p {{ margin: 0; color: #43505e; font-size: 0.93rem; }}
.word {{ display: flex; align-items: center; margin: 6px 0; font-size: 0.95rem; }}
.word .w {{ width: 34%; color: #1B2430; }}
.word .bar {{ height: 14px; border-radius: 7px; }}
.word .v {{ margin-left: 8px; color: #5b6875; font-size: 0.85rem; }}
.foot {{ text-align: center; color: #8a96a3; font-size: 0.82rem; margin-top: 28px; }}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- mô hình
@st.cache_resource  # nạp mô hình 1 lần cho mọi người dùng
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


def word_bars(df: pd.DataFrame) -> str:
    """Vẽ thanh đóng góp của từng từ: xanh kéo về Tích cực, đỏ kéo về Tiêu cực."""
    if df.empty:
        return "<p style='color:#5b6875'>Không có từ nào trong câu nằm trong từ điển của mô hình.</p>"
    top = max(df["đóng góp"].abs().max(), 1e-9)
    rows = []
    for word, val in zip(df["từ / cụm từ"], df["đóng góp"]):
        color = GREEN if val >= 0 else RED
        width = max(4, int(abs(val) / top * 60))
        rows.append(f"<div class='word'><span class='w'>{word.replace('_', ' ')}</span>"
                    f"<span class='bar' style='width:{width}%;background:{color}'></span>"
                    f"<span class='v'>{val:+.2f}</span></div>")
    return "".join(rows)


def bars_html(words, values, color: str) -> str:
    """Thanh ngang cho danh sách từ khóa (dùng chung một màu)."""
    top = max(max(values, default=0), 1e-9)
    return "".join(
        f"<div class='word'><span class='w'>{w.replace('_', ' ')}</span>"
        f"<span class='bar' style='width:{max(4, int(v / top * 60))}%;background:{color}'></span>"
        f"<span class='v'>{v:.2f}</span></div>" for w, v in zip(words, values))


def read_csv_any(up) -> pd.DataFrame:
    """Đọc CSV từ nhiều nguồn: thử UTF-8 trước, rồi bảng mã Windows tiếng Việt (CSV của Excel);
    đoán dấu phân cách trong số , ; tab | (mặc định là dấu phẩy)."""
    raw = up.getvalue()
    for enc in ("utf-8-sig", "cp1258", "cp1252"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("không nhận ra bảng mã của file")
    try:
        sep = csv.Sniffer().sniff(text[:5000], delimiters=",;\t|").delimiter
    except csv.Error:  # file chỉ có 1 cột -> không có dấu phân cách
        sep = ","
    return pd.read_csv(io.StringIO(text), sep=sep)


def keyword_impact(pipe, texts, k: int = 10):
    """Cộng dồn đóng góp (TF-IDF × trọng số) của từng từ trên toàn bộ file.
    Âm nhiều nhất = từ kéo khách về phía chê; dương nhiều nhất = từ kéo về phía khen."""
    clean = pipe.named_steps["prep"].transform(list(texts))
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    w = clf.coef_[0] if hasattr(clf, "coef_") else clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    total = np.asarray(vec.transform(clean).multiply(w).sum(axis=0)).ravel()
    names = vec.get_feature_names_out()
    neg = [(names[i], -total[i]) for i in np.argsort(total)[:k] if total[i] < 0]
    pos = [(names[i], total[i]) for i in np.argsort(total)[::-1][:k] if total[i] > 0]
    return neg, pos


if not BEST_MODEL_FILE.exists():
    st.error("Chưa có mô hình. Hãy chạy: python src/step6_train.py")
    st.stop()

pipe, meta = load()
f1 = meta["test_metrics"]["test_macro_f1"]

# ----------------------------------------------------------------------------- thanh bên
with st.sidebar:
    st.markdown("### 📶 NLP01 · Sentiment")
    st.metric("Macro F1 (tập test)", f"{f1:.4f}")
    st.metric("Accuracy (tập test)", f"{meta['test_metrics']['test_accuracy']:.4f}")
    st.caption(f"Mô hình **{meta['best_model']}** + TF-IDF · huấn luyện trên {meta['n_train']:,} review")
    st.divider()
    st.markdown("**☁️ Hạ tầng**")
    st.caption("Microsoft Azure App Service · Linux · Python 3.12 · gói Basic B1 · vùng Korea Central · "
               "CI/CD bằng GitHub Actions")
    st.divider()
    st.markdown("**📖 Cách dùng**")
    st.caption("1. Tab *Một review*: nhập câu hoặc bấm câu mẫu → **Phân tích**.\n\n"
               "2. Tab *Nhiều review*: tải file CSV → xem tổng quan, từ khóa nổi bật, thống kê theo nhóm → tải kết quả.")
    st.divider()
    st.caption("Nhóm: Tráng Văn Đạt · Lường Thị Nga · Sùng A Chính · Heuangsombat Koymany\n\n"
               "Học phần Điện toán đám mây · ICTU")

# ----------------------------------------------------------------------------- tiêu đề
st.markdown(f"""
<div class="hero">
  <h1>📶 Phân tích cảm xúc review ứng dụng nhà mạng</h1>
  <p>Nhập review của khách hàng về My Viettel, My VNPT, My MobiFone… mô hình cho biết khách đang khen hay chê, và vì sao.</p>
  <div class="chips">
    <span class="chip">🤖 {meta['best_model']} + TF-IDF</span>
    <span class="chip">🎯 Macro F1 {f1:.4f}</span>
    <span class="chip">📚 {meta['n_train']:,} review huấn luyện</span>
    <span class="chip">☁️ Azure App Service</span>
  </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["✍️ Một review", "📄 Nhiều review (CSV)", "ℹ️ Giới thiệu"])

# ----------------------------------------------------------------------------- tab 1
SAMPLES = {
    "😡 Câu chê": "App hay bị trừ tiền data vô lý, gọi tổng đài ko ai nghe",
    "😊 Câu khen": "App dùng rất tiện, đăng ký gói cước nhanh, giao diện dễ dùng",
    "😐 Vừa khen vừa chê": "Giao diện đẹp nhưng hay bị lỗi đăng nhập, phải thử lại mấy lần",
}
if "review" not in st.session_state:
    st.session_state["review"] = SAMPLES["😡 Câu chê"]
if "history" not in st.session_state:
    st.session_state["history"] = []  # lịch sử phân tích trong phiên làm việc hiện tại


def use_sample(text: str):
    st.session_state["review"] = text


with tab1:
    st.caption("Thử nhanh với câu mẫu:")
    cols = st.columns(len(SAMPLES))
    for c, (name, text) in zip(cols, SAMPLES.items()):
        c.button(name, on_click=use_sample, args=(text,), width="stretch")

    txt = st.text_area("Nội dung review", key="review", height=110,
                       placeholder="Ví dụ: mạng chập chờn, nạp tiền xong không thấy cộng…")
    if st.button("🔍 Phân tích", type="primary") and txt.strip():
        p = float(positive_score(pipe, [txt])[0])
        lab = int(p >= 0.5)
        conf = max(p, 1 - p)
        color = GREEN if lab == 1 else RED
        icon = "😊" if lab == 1 else "😡"
        left, right = st.columns([1, 1.15], gap="large")
        with left:
            st.markdown(f"""
            <div class="result" style="background:{color}">
              <p class="lab">{icon} {LABEL_NAMES[lab]}</p>
              <p class="sub">Độ tin cậy {conf:.0%} · điểm tích cực {p:.2f}</p>
            </div>""", unsafe_allow_html=True)
            st.progress(p, text=f"Thang điểm: 0 = rất tiêu cực · 1 = rất tích cực (ngưỡng 0,5)")
            with st.expander("Văn bản sau tiền xử lý (mô hình 'nhìn thấy' gì?)"):
                st.code(pipe.named_steps["prep"].transform([txt])[0])
        with right:
            st.markdown("**Từ ảnh hưởng nhiều nhất**")
            st.caption("🟩 kéo về Tích cực · 🟥 kéo về Tiêu cực")
            st.markdown(word_bars(explain(pipe, txt)), unsafe_allow_html=True)
        st.session_state["history"].insert(0, {
            "Thời gian": pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").strftime("%H:%M:%S"),
            "Review": txt.strip(), "Kết quả": LABEL_NAMES[lab], "Điểm tích cực": round(p, 3)})
        st.session_state["history"] = st.session_state["history"][:20]

    hist = st.session_state["history"]
    if hist:
        st.markdown("---")
        h1, h2 = st.columns([4, 1])
        h1.markdown(f"**🕘 Lịch sử phân tích trong phiên** ({len(hist)} câu)")
        if h2.button("Xóa lịch sử", width="stretch"):
            st.session_state["history"] = []
            st.rerun()
        hdf = pd.DataFrame(hist)
        n_pos_h = int((hdf["Kết quả"] == LABEL_NAMES[1]).sum())
        st.caption(f"😊 {n_pos_h} tích cực · 😡 {len(hdf) - n_pos_h} tiêu cực")
        st.dataframe(hdf, width="stretch", hide_index=True, column_config={
            "Điểm tích cực": st.column_config.ProgressColumn(
                "Điểm tích cực", min_value=0.0, max_value=1.0, format="%.2f")})

# ----------------------------------------------------------------------------- tab 2
with tab2:
    mode = st.radio("Nguồn dữ liệu", ["📁 Tải file CSV", "📋 Dán bình luận"], horizontal=True,
                    help="Dán bình luận: copy bình luận từ Google Play, Facebook, Shopee… mỗi dòng một bình luận.")
    df, col = None, None
    if mode == "📁 Tải file CSV":
        st.session_state.pop("pasted_df", None)
        up = st.file_uploader("Chọn file CSV có cột chứa nội dung review", type="csv")
        if up is None:
            st.info("Tải lên file CSV. Ứng dụng tự nhận mã hóa (UTF-8 hoặc CSV của Excel) và dấu phân cách, "
                    "rồi tự chọn cột có nội dung chữ dài nhất làm cột review.")
        else:
            try:
                df = read_csv_any(up)
            except Exception as e:  # file hỏng hoặc không phải CSV
                st.error(f"Không đọc được file: {e}. Hãy lưu lại bằng Excel → Save As → **CSV UTF-8**.")
            if df is not None and len(df.columns) > 0:
                # Tự chọn sẵn cột chữ có nội dung dài nhất (thường là cột review), người dùng vẫn đổi được
                text_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
                default = (max(text_cols, key=lambda c: df[c].astype(str).str.len().mean())
                           if text_cols else df.columns[0])
                col = st.selectbox("Cột chứa nội dung review", df.columns,
                                   index=list(df.columns).index(default))
    else:
        pasted = st.text_area("Dán bình luận vào đây (mỗi dòng một bình luận)", height=200,
                              placeholder="Mạng chập chờn cả tuần nay\nNạp thẻ nhanh, app dễ dùng\n…")
        if st.button("🔍 Phân tích các bình luận", type="primary"):
            lines = [ln.strip() for ln in pasted.splitlines() if ln.strip()]
            if lines:
                st.session_state["pasted_df"] = pd.DataFrame({"Noi_dung": lines})
            else:
                st.warning("Chưa có bình luận nào.")
        if "pasted_df" in st.session_state:
            df, col = st.session_state["pasted_df"].copy(), "Noi_dung"

    if df is not None and col is not None and len(df) > 0:
        texts = df[col].fillna("").astype(str)
        df["diem_tich_cuc"] = positive_score(pipe, texts).round(3)
        df["du_doan"] = (df["diem_tich_cuc"] >= 0.5).astype(int).map(LABEL_NAMES)

        n = len(df)
        n_neg = int((df.du_doan == LABEL_NAMES[0]).sum())
        n_pos = n - n_neg
        m1, m2, m3 = st.columns(3)
        m1.metric("Tổng số review", f"{n:,}")
        m2.metric("😡 Tiêu cực", f"{n_neg:,}", f"{n_neg / max(n, 1):.0%}", delta_color="off")
        m3.metric("😊 Tích cực", f"{n_pos:,}", f"{n_pos / max(n, 1):.0%}", delta_color="off")

        t_over, t_kw, t_grp, t_data = st.tabs(
            ["📊 Tổng quan", "🔑 Từ khóa nổi bật", "🗂️ Theo nhóm / thời gian", "📋 Dữ liệu"])

        with t_over:
            chart = pd.DataFrame({"Số review": [n_neg, n_pos]}, index=[LABEL_NAMES[0], LABEL_NAMES[1]])
            st.bar_chart(chart, horizontal=True, height=180, color=TEAL)
            bins = pd.cut(df["diem_tich_cuc"], bins=[0, .2, .4, .6, .8, 1.0], include_lowest=True,
                          labels=["0–0,2", "0,2–0,4", "0,4–0,6", "0,6–0,8", "0,8–1"])
            st.markdown("**Phân bố điểm tích cực**")
            st.caption("Cột ở giữa (0,4–0,6) là các review mô hình phân vân, nên đọc lại bằng mắt.")
            st.bar_chart(bins.value_counts(sort=False).rename("Số review"), height=220, color=NAVY)

        with t_kw:
            st.caption("Cộng dồn ảnh hưởng của từng từ trên toàn bộ file: cho biết khách chê vì điều gì, khen vì điều gì.")
            neg_kw, pos_kw = keyword_impact(pipe, texts)
            k1, k2 = st.columns(2, gap="large")
            with k1:
                st.markdown("**😡 Từ khóa khiến khách chê**")
                st.markdown(bars_html([w for w, _ in neg_kw], [v for _, v in neg_kw], RED)
                            or "<p>Không có.</p>", unsafe_allow_html=True)
            with k2:
                st.markdown("**😊 Từ khóa khiến khách khen**")
                st.markdown(bars_html([w for w, _ in pos_kw], [v for _, v in pos_kw], GREEN)
                            or "<p>Không có.</p>", unsafe_allow_html=True)

        with t_grp:
            base = [c for c in df.columns if c not in (col, "du_doan", "diem_tich_cuc")]
            group_cols = [c for c in base if 2 <= df[c].nunique() <= 15]
            date_cols = [c for c in base if any(key in c.lower() for key in ("ngay", "date", "time", "thoi_gian"))]
            order = [LABEL_NAMES[0], LABEL_NAMES[1]]
            if group_cols:
                gcol = st.selectbox("Thống kê theo cột", group_cols,
                                    index=next((i for i, c in enumerate(group_cols)
                                                if any(key in c.lower() for key in ("app", "ung_dung", "sao"))), 0))
                ct = pd.crosstab(df[gcol].astype(str), df["du_doan"]).reindex(columns=order, fill_value=0)
                st.bar_chart(ct, color=[RED, GREEN], height=300)
            if date_cols:
                dates = pd.to_datetime(df[date_cols[0]], errors="coerce")
                if dates.notna().mean() > 0.5:
                    st.markdown(f"**Số review theo ngày** (cột `{date_cols[0]}`)")
                    ct_d = pd.crosstab(dates.dt.date, df["du_doan"]).reindex(columns=order, fill_value=0)
                    st.line_chart(ct_d, color=[RED, GREEN], height=260)
            if not group_cols and not date_cols:
                st.info("File chưa có cột phân nhóm (ví dụ tên ứng dụng, số sao) hoặc cột ngày để thống kê thêm.")

        with t_data:
            show = st.radio("Hiển thị", ["Tất cả", LABEL_NAMES[0], LABEL_NAMES[1]], horizontal=True)
            view = df if show == "Tất cả" else df[df.du_doan == show]
            st.dataframe(
                view[[col, "du_doan", "diem_tich_cuc"]].head(300),
                width="stretch", hide_index=True,
                column_config={
                    col: st.column_config.TextColumn("Nội dung review", width="large"),
                    "du_doan": st.column_config.TextColumn("Dự đoán"),
                    "diem_tich_cuc": st.column_config.ProgressColumn(
                        "Điểm tích cực", min_value=0.0, max_value=1.0, format="%.2f"),
                },
            )
        st.download_button("⬇️ Tải kết quả (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                           "ket_qua_du_doan.csv", "text/csv", type="primary")

# ----------------------------------------------------------------------------- tab 3
with tab3:
    st.markdown("#### Quy trình xử lý một review")
    steps = [
        ("1 · Tiền xử lý", "Chuẩn hóa Unicode, dấu thanh, teencode, emoji; tách từ tiếng Việt bằng pyvi."),
        ("2 · TF-IDF", "Biến câu thành vector số theo tần suất từ và cụm 1–3 từ."),
        ("3 · Linear SVC", "Phân loại Tích cực / Tiêu cực; khoảng cách tới siêu phẳng đổi thành điểm 0–1."),
        ("4 · Giải thích", "Đóng góp của từng từ = TF-IDF × trọng số mô hình."),
    ]
    cols = st.columns(len(steps))
    for c, (h, d) in zip(cols, steps):
        c.markdown(f"<div class='card'><h4>{h}</h4><p>{d}</p></div>", unsafe_allow_html=True)

    st.markdown("#### Kết quả trên tập test")
    t = meta["test_metrics"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Macro F1", f"{t['test_macro_f1']:.4f}")
    k2.metric("Accuracy", f"{t['test_accuracy']:.4f}")
    k3.metric("F1 Tiêu cực", f"{t['test_f1_tieu_cuc']:.4f}")
    k4.metric("F1 Tích cực", f"{t['test_f1_tich_cuc']:.4f}")

    st.markdown("#### Hạ tầng triển khai")
    infra = [
        ("☁️ Azure App Service", "Web App Linux, Python 3.12, gói Basic B1 (1,75 GB RAM), vùng Korea Central."),
        ("🔁 CI/CD", "Mỗi lần git push lên nhánh main, GitHub Actions tự build và deploy."),
        ("📈 Giám sát", "Log stream và Metrics trên Azure Portal theo dõi log, bộ nhớ, số request."),
    ]
    cols = st.columns(len(infra))
    for c, (h, d) in zip(cols, infra):
        c.markdown(f"<div class='card'><h4>{h}</h4><p>{d}</p></div>", unsafe_allow_html=True)

st.markdown("<div class='foot'>Nhóm NLP01 · Học phần Điện toán đám mây · Trường ĐH CNTT & Truyền thông – ĐH Thái Nguyên</div>",
            unsafe_allow_html=True)
