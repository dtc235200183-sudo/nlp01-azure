# -*- coding: utf-8 -*-
"""Cấu hình chung của dự án NLP-01 (lĩnh vực: ứng dụng nhà mạng viễn thông).

Gom mọi đường dẫn và hằng số về một chỗ:
- Tất cả các bước dùng chung đường dẫn -> không bị lệch file giữa các bước.
- RANDOM_STATE cố định ở mọi nơi có ngẫu nhiên -> chạy lại ra đúng kết quả cũ
  (rubric tiêu chí 6: khả năng tái lập).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---- Thư mục dữ liệu: raw (thô) -> interim (trung gian) -> processed (sạch) ----
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"

for _d in (DATA_RAW, DATA_INTERIM, DATA_PROCESSED, FIGURES, TABLES):
    _d.mkdir(parents=True, exist_ok=True)

# ---- File đầu ra của từng bước ----
RAW_FILE = DATA_RAW / "telecom_reviews_raw.csv"              # Bước 1
ANON_FILE = DATA_INTERIM / "telecom_reviews_anonymized.csv"  # Bước 2
CLEAN_FILE = DATA_INTERIM / "telecom_reviews_clean.csv"      # Bước 3
NEUTRAL_FILE = DATA_INTERIM / "telecom_reviews_3star.csv"    # Bước 3 (3 sao, để dành)
PREPROCESSED_FILE = DATA_PROCESSED / "telecom_reviews_preprocessed.csv"  # Bước 5

RANDOM_STATE = 42

# ---- Huấn luyện (Bước 6–7) ----
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
SPLIT_FILE = DATA_PROCESSED / "train_test_split.csv"   # lưu lại review nào thuộc train/test
BEST_MODEL_FILE = MODELS_DIR / "sentiment_pipeline.joblib"
ALL_MODELS_FILE = MODELS_DIR / "all_tuned_models.joblib"
TEST_SIZE = 0.2   # 80% train (tinh chỉnh bằng 5-fold CV) / 20% test khóa kín
CV_FOLDS = 5

# ---- Các app được thu thập ----
# gp_id  : mã gói trên Google Play (trong URL ...details?id=<gp_id>)
# ios_id : mã số trên App Store (trong URL .../id<ios_id>)
# gp_search: từ khóa dự phòng nếu gp_id sai -> script tự tìm lại mã đúng
APPS = {
    "My Viettel": {"gp_id": "com.vttm.vietteldiscovery", "ios_id": "1014838705",
                   "gp_search": "My Viettel", "developer_kw": "viettel"},
    "My VNPT": {"gp_id": "com.vnp.myvinaphone", "ios_id": "1017188399",
                "gp_search": "My VNPT", "developer_kw": "vnpt"},
    "My MobiFone": {"gp_id": "vms.com.vn.mymobifone", "ios_id": "719320091",
                    "gp_search": "My MobiFone", "developer_kw": "mobifone"},
    # Mở rộng thêm (nhà mạng con của MobiFone + nhà cung cấp Internet FPT Telecom)
    "Saymee": {"gp_id": "vn.saymee.android", "ios_id": "1661512595",
               "gp_search": "Saymee", "developer_kw": "mobifone"},
    "Hi FPT": {"gp_id": "com.rad.hifpt", "ios_id": "1144417173",
               "gp_search": "Hi FPT", "developer_kw": "fpt"},
}
# gp_id = None nghĩa là CHƯA có mã Google Play. Cách lấy: mở play.google.com trên trình
# duyệt, tìm tên app, bấm vào app, copy phần sau "id=" trên thanh địa chỉ, dán vào đây.

# ---- Gán nhãn 2 lớp ----
# 1-2 sao -> 0 (Tiêu cực); 4-5 sao -> 1 (Tích cực); 3 sao -> loại (mơ hồ)
NEG_RATINGS = {1, 2}
POS_RATINGS = {4, 5}
LABEL_NAMES = {0: "Tiêu cực", 1: "Tích cực"}
