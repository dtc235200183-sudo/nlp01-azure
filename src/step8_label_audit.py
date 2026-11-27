# -*- coding: utf-8 -*-
"""BƯỚC 8 – KIỂM TRA CHẤT LƯỢNG NHÃN BẰNG TAY (gán nhãn thủ công một mẫu).

Vấn đề: nhãn lấy từ số sao là "nhãn yếu" (weak label). Error analysis ở Bước 7
cho thấy nhiều review chê rõ ràng vẫn được 4–5★ ("Viettel quá tệ" – 5★).
=> Điểm Macro F1 đo trên nhãn số sao có thể ĐÁNH GIÁ THẤP mô hình.

Cách kiểm chứng: người gán nhãn tay 300 review ngẫu nhiên trong tập TEST, KHÔNG
được nhìn số sao (gán nhãn "mù" – tránh thiên kiến). Sau đó so sánh:
  (a) nhãn số sao  vs nhãn người  -> bao nhiêu % nhãn số sao bị sai?
  (b) mô hình      vs nhãn người  -> Macro F1 "thật" của mô hình
  (c) mô hình      vs nhãn số sao -> Macro F1 trên cùng 300 câu (để so với b)
Nếu có 2 người cùng gán (cột nhan_tay_2) -> tính Cohen's kappa = độ đồng thuận.

Chạy:
  python src/step8_label_audit.py create   # tạo file để gán nhãn
  ... mở reports/tables/b8_label_audit.csv bằng Excel, điền cột nhan_tay ...
  python src/step8_label_audit.py score    # tính kết quả

Quy ước điền cột nhan_tay:  0 = Tiêu cực, 1 = Tích cực,
                            để TRỐNG nếu không xác định được (vừa khen vừa chê, vô nghĩa).
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (BEST_MODEL_FILE, MODELS_DIR, PREPROCESSED_FILE,  # noqa: E402
                        RANDOM_STATE, REPORTS, SPLIT_FILE, TABLES)

AUDIT_FILE = TABLES / "b8_label_audit.csv"   # file nhóm điền (không có số sao)
KEY_FILE = MODELS_DIR / "b8_audit_key.csv"   # đáp án số sao, để riêng – không mở khi gán
N_SAMPLES = 300


def create():
    if AUDIT_FILE.exists():
        sys.exit(f"[!] {AUDIT_FILE.name} đã tồn tại – không ghi đè để khỏi mất nhãn đã điền. "
                 "Muốn tạo lại thì xóa file đó trước.")
    df = pd.read_csv(PREPROCESSED_FILE)
    split = pd.read_csv(SPLIT_FILE)
    te = df.merge(split[split.split == "test"], on="review_id")
    # Lấy mẫu phân tầng theo số sao -> đủ đại diện cho cả 1, 2, 4, 5★
    n_per_star = N_SAMPLES // te["rating"].nunique()
    s = pd.concat([g.sample(min(n_per_star, len(g)), random_state=RANDOM_STATE)
                   for _, g in te.groupby("rating")])
    s = s.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)  # xáo trộn thứ tự
    s.insert(0, "stt", range(1, len(s) + 1))
    s[["stt", "review_id", "app_name", "text"]].assign(nhan_tay="", nhan_tay_2="", ghi_chu="") \
        .to_csv(AUDIT_FILE, index=False, encoding="utf-8-sig")
    s[["review_id", "rating", "label"]].to_csv(KEY_FILE, index=False, encoding="utf-8-sig")
    print(f"[v] Đã tạo {AUDIT_FILE} ({len(s)} câu, phân bố sao: "
          f"{s.rating.value_counts().sort_index().to_dict()})")
    print("    Mở bằng Excel, điền cột nhan_tay (0 = Tiêu cực, 1 = Tích cực, trống = không rõ).")
    print("    Nếu có bạn thứ 2 gán độc lập -> điền cột nhan_tay_2 (KHÔNG xem cột của bạn kia).")


def to_label(v):
    try:
        v = int(float(v))
        return v if v in (0, 1) else None
    except (TypeError, ValueError):
        return None


def score():
    a = pd.read_csv(AUDIT_FILE)
    key = pd.read_csv(KEY_FILE)
    d = a.merge(key, on="review_id")
    d["h1"] = d["nhan_tay"].map(to_label)
    d["h2"] = d["nhan_tay_2"].map(to_label) if "nhan_tay_2" in d else None
    n_total = len(d)
    d = d[d["h1"].notna()].copy()
    if d.empty:
        sys.exit("[!] Chưa có câu nào được điền nhan_tay (0 hoặc 1).")
    d["h1"] = d["h1"].astype(int)
    pipe = joblib.load(BEST_MODEL_FILE)
    d["model"] = pipe.predict(d["text"].astype(str))

    def m(y, p):
        return {"accuracy": round(accuracy_score(y, p), 4),
                "macro_f1": round(f1_score(y, p, average="macro"), 4)}

    res = pd.DataFrame([
        {"so_sanh": "Nhãn số sao  vs  Nhãn người", **m(d.h1, d.label)},
        {"so_sanh": "Mô hình  vs  Nhãn số sao", **m(d.label, d.model)},
        {"so_sanh": "Mô hình  vs  Nhãn người (điểm 'thật')", **m(d.h1, d.model)},
    ])
    wrong_star = d[d.h1 != d.label]
    by_star = ((d.h1 != d.label).groupby(d.rating).mean() * 100).round(1) \
        .rename("ti_le_nhan_so_sao_sai_%")
    res.to_csv(TABLES / "b8_audit_result.csv", index=False, encoding="utf-8-sig")
    wrong_star[["stt", "app_name", "rating", "h1", "text", "ghi_chu"]] \
        .to_csv(TABLES / "b8_star_label_errors.csv", index=False, encoding="utf-8-sig")

    L = ["# Kiểm tra nhãn bằng tay – Bước 8\n",
         f"- Đã gán nhãn: **{len(d)}/{n_total}** câu "
         f"(bỏ trống {n_total - len(d)} câu không xác định được)",
         f"- Nhãn số sao SAI so với người đọc: **{len(wrong_star)} câu = "
         f"{len(wrong_star) / len(d):.1%}**\n",
         "## So sánh\n", res.to_markdown(index=False), "\n",
         "## Tỉ lệ nhãn số sao sai theo từng mức sao\n", by_star.to_markdown(), "\n"]
    d2 = d[d["h2"].notna()] if d["h2"] is not None else pd.DataFrame()
    if len(d2) >= 20:
        k = cohen_kappa_score(d2.h1, d2.h2.astype(int))
        L += [f"## Độ đồng thuận giữa 2 người gán nhãn\n",
              f"- {len(d2)} câu cả 2 người cùng gán | Cohen's kappa = **{k:.3f}** "
              "(> 0.8: rất tốt, 0.6–0.8: tốt, < 0.6: cần thống nhất lại quy tắc)\n"]
    L.append("Chi tiết các câu nhãn số sao sai: tables/b8_star_label_errors.csv")
    (REPORTS / "b8_label_audit_summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "create":
        create()
    elif mode == "score":
        score()
    else:
        print(__doc__)
