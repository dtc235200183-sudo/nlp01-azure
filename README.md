# NLP-01 · Phân tích quan điểm review ứng dụng nhà mạng viễn thông

**Lĩnh vực:** My Viettel · My VNPT · My MobiFone (Google Play + App Store)
**Bài toán:** Phân loại 2 lớp: **Tiêu cực (0)** (1–2★) / **Tích cực (1)** (4–5★); review 3★ được tách riêng.
**Tiến độ hiện tại:** Bước 1 → Bước 8 + demo Streamlit.

```
NLP01_VienThong/
├── src/
│   ├── config.py              đường dẫn, mã app, quy tắc gán nhãn, random_state = 42
│   ├── step1_crawl.py         B1  Thu thập review
│   ├── step2_anonymize.py     B2  Ẩn danh thông tin cá nhân (PII)
│   ├── step3_clean_label.py   B3  Làm sạch sơ bộ + gán nhãn 2 lớp
│   ├── step4_eda.py           B4  Phân tích khám phá dữ liệu (EDA)
│   ├── step5_preprocess.py    B5  Tiền xử lý văn bản + thống kê
│   ├── text_preprocessor.py   Pipeline 7 giai đoạn (dùng lại khi huấn luyện và làm demo)
│   ├── pii.py                 Regex che SĐT / email / dãy số dài
│   └── resources.py           Từ điển teencode viễn thông, từ phủ định, stopwords
├── tests/test_preprocessing.py   20 test tự động (pytest)
├── data/raw → data/interim → data/processed
└── reports/  figures/ (biểu đồ) · tables/ (bảng số liệu) · *.md (tóm tắt)
```

---

## 0. Cài đặt (làm 1 lần)

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt
pytest -q                          # phải ra "20 passed"
```

> ⚠️ Bắt buộc phải cài được **pyvi**. Nếu chưa có, Bước 5 sẽ in cảnh báo và chạy mà **không tách từ ghép** ("đăng ký" sẽ không được nối thành "đăng_ký").

Mỗi bước bên dưới chạy **từ thư mục gốc** của dự án. Chạy xong bước nào thì kiểm tra theo checklist của bước đó rồi mới chạy bước tiếp theo.

---

## Bước 1 · Thu thập dữ liệu

```bash
python src/step1_crawl.py --per-star 50      # chạy thử trước (~3 phút)
python src/step1_crawl.py                    # chạy thật: 600 review / mức sao / app
```

**Cách làm:**
- **Google Play:** lấy riêng từng mức 1★ đến 5★. Nếu chỉ lấy review "mới nhất" thì 1★ sẽ áp đảo, lớp Tích cực bị quá ít.
- **App Store:** dùng RSS của Apple, lấy tối đa 500 review mới nhất cho mỗi app.
- **Riêng tư:** không lưu tên hay ảnh người dùng ngay từ lúc thu thập. Mã review được băm bằng SHA-256.
- **Lịch sự với máy chủ:** mỗi request nghỉ ngẫu nhiên 1–2,5 giây, gặp lỗi mạng thì thử lại tối đa 3 lần.

**✅ Kiểm tra:**
- [ ] Ở dòng `[GP] My MobiFone: tìm thấy ...`, mở `play.google.com/store/apps/details?id=<mã>` xem có đúng app không. Nếu đúng thì ghi mã đó vào `gp_id` trong `config.py`.
- [ ] Bảng cuối cùng in ra có đủ 3 app × 2 nền tảng, và mỗi mức sao đều có review.
- [ ] Mở `data/raw/telecom_reviews_raw.csv` bằng Excel và đọc khoảng 20 dòng xem nội dung có hợp lý không.

**📝 Báo cáo – Chương 2:** mô tả công cụ thu thập, bảng lược đồ dữ liệu (các cột của file thô), và lý do chọn cách lấy phân tầng theo số sao.

---

## Bước 2 · Ẩn danh hóa thông tin cá nhân (PII)

```bash
python src/step2_anonymize.py
```

Script che số điện thoại thành `[SDT]`, email thành `[EMAIL]`, dãy 9–16 chữ số (số tài khoản, số thẻ, CCCD, serial thẻ cào) thành `[SO_DAI]`.
Số tổng đài 1800/1900 được **giữ lại** vì không phải thông tin cá nhân.

**✅ Kiểm tra:**
- [ ] Mở `reports/tables/b2_pii_examples.csv` xem có câu nào bị che nhầm không.

**📝 Báo cáo – mục 2.5:** cơ sở pháp lý (Nghị định 13/2023/NĐ-CP), kèm bảng `b2_pii_stats.csv` (số liệu thật).

---

## Bước 3 · Làm sạch sơ bộ và gán nhãn

```bash
python src/step3_clean_label.py
```

**Các thao tác:**
- Ghép tiêu đề với nội dung (riêng review App Store có tiêu đề).
- Bỏ review rỗng.
- Bỏ review trùng mã và trùng nội dung. Trùng nội dung phải bỏ vì nếu cùng một câu nằm ở cả train lẫn test thì điểm test sẽ cao giả tạo (rò rỉ dữ liệu).
- Lọc bỏ review tiếng Anh.
- Gán nhãn 2 lớp theo số sao; review 3★ tách ra file riêng.

**✅ Kiểm tra:**
- [ ] `b3_cleaning_log.csv`: số dòng bị loại ở mỗi bước có hợp lý không.
- [ ] `b3_conflicting_labels.csv`: những câu giống nhau nhưng người cho 1★, người cho 5★. Đây là bằng chứng cho **nhiễu nhãn**, nên đưa vào báo cáo.
- [ ] `b3_english_examples.csv`: có câu tiếng Việt nào bị loại nhầm không.

**📝 Báo cáo:** bảng quy trình làm sạch (lấy từ `b3_cleaning_log.csv`) và quy tắc gán nhãn.

---

## Bước 4 · Phân tích khám phá dữ liệu (EDA)

```bash
python src/step4_eda.py
```

Đầu ra gồm 4 biểu đồ (`reports/figures/b4_*.png`), các bảng số liệu (`reports/tables/b4_*.csv`) và file **`reports/b4_eda_summary.md`**. File tóm tắt này chứa sẵn mọi con số chính.

**✅ Kiểm tra (đây là chỗ bạn phải tự suy nghĩ để viết nhận xét):**
- [ ] Hai lớp lệch nhau bao nhiêu lần? (Nếu lệch trên 1,5 lần thì cần chỉ số Macro F1 và `class_weight`.)
- [ ] App nào bị chê nhiều nhất? Đọc khoảng 20 review tiêu cực của app đó để tìm nguyên nhân (mất sóng, trừ tiền, gói cước, không đăng nhập được, chuẩn hóa thông tin thuê bao...).
- [ ] Biểu đồ theo tháng có đợt tăng đột biến nào không? Nếu có, tháng đó có sự kiện gì?
- [ ] Có review spam hoặc quảng cáo (mã giới thiệu, link) bị gán nhãn Tích cực không?

**📝 Báo cáo – mục 2.3 và 2.4.** ⚠️ Chỉ ghi những con số có trong file đầu ra, **không tự điền số**.

---

## Bước 5 · Tiền xử lý văn bản

```bash
python src/step5_preprocess.py
```

**Pipeline 7 giai đoạn** (file `src/text_preprocessor.py`):

| Giai đoạn | Việc làm | Ví dụ |
|---|---|---|
| G1 | Che thông tin cá nhân còn sót | `0912 345 678` → `[SDT]` |
| G2 | Chuẩn hóa Unicode NFC, chữ thường, **vị trí dấu thanh** | `huỷ, khoá, xoá` → `hủy, khóa, xóa` |
| G3 | Xóa URL/HTML; đổi emoji thành token cảm xúc; rút gọn từ kéo dài; xử lý số sao và số tiền | `😡` → `emoneg`, `chánnnn` → `chán`, `0 sao` → `sao0`, `70k` → `toktien` |
| G4 | Chuẩn hóa teencode **theo miền viễn thông**, gộp từ chửi tục | `ko dk dc` → `không đăng ký được` |
| G5 | Tách từ bằng pyvi | `đăng ký` → `đăng_ký` |
| G6 | Gộp từ phủ định với từ ngay sau | `không được` → `không_được` |
| G7 | Bỏ từ dừng **có kiểm soát** | bỏ "và, của, tôi"; giữ "không, rất, nhưng, bị"; bỏ tên thương hiệu |

**✅ Kiểm tra:**
- [ ] Dòng đầu tiên in ra phải là `Bộ tách từ: pyvi`.
- [ ] `b5_before_after_samples.csv`: đọc cả 12 mẫu. Câu sau xử lý có còn giữ được ý khen hay chê không?
- [ ] `b5_unknown_short_tokens.csv`: các từ không có nguyên âm thường là viết tắt. Thêm vào `TEENCODE` trong `resources.py`, chạy lại Bước 5 và `pytest`. **Ghi lại quá trình này vào báo cáo.**
- [ ] `b5_teencode_hits.csv`: có thay thế nào sai nghĩa không? Ví dụ "dk" ở dữ liệu của mình có thật là "đăng ký" không.
- [ ] `b5_stage_trace.md`: chọn 1 ví dụ đẹp để vẽ hình minh họa pipeline cho báo cáo.

**📝 Báo cáo – Chương 3:**
- Bảng trước/sau: `b5_before_after_samples.csv`.
- Bảng hiệu quả tiền xử lý: `b5_preprocessing_stats.csv`. Đây là **số liệu thật** về kích thước từ vựng, số lần mỗi giai đoạn tác động...
- Hình top n-gram: `b5_01`, `b5_02`.

---

## Bước 6 · Vector hóa TF-IDF + huấn luyện

```bash
python src/step6_train.py        # 2–5 phút
```

**Các thao tác:**
- Chia dữ liệu 80% train / 20% test, **phân tầng theo nhãn** để tỉ lệ Tiêu cực/Tích cực ở hai tập giống nhau.
- **Baseline:** Naive Bayes, tham số mặc định.
- Tinh chỉnh 3 mô hình **Naive Bayes, Logistic Regression, LinearSVC** bằng GridSearchCV 5-fold trên tập train, chấm theo **Macro F1**. Có thử `class_weight="balanced"` để xử lý dữ liệu lệch lớp.
- TF-IDF nằm **trong Pipeline**, nên ở mỗi fold nó chỉ học từ dữ liệu train → không rò rỉ dữ liệu.
- **Chọn mô hình theo điểm CV**, không theo tập test.
- **Ablation:** chạy thêm một lần tắt bước gộp phủ định để đo xem bước này đóng góp bao nhiêu.

**Đầu ra:**
- `models/sentiment_pipeline.joblib`: pipeline hoàn chỉnh, nhận vào câu gốc chưa xử lý.
- Các bảng `b6_*.csv` và hình `b6_model_comparison.png`.

## Bước 7 · Đánh giá, phân tích lỗi, mở rộng

```bash
python src/step7_evaluate.py
streamlit run app.py             # demo trên trình duyệt
```

**Đầu ra:**
- Ma trận nhầm lẫn của 3 mô hình.
- Báo cáo phân loại (precision / recall / F1 từng lớp).
- Top đặc trưng mỗi lớp.
- **`b7_error_analysis.csv`**: các câu đoán sai, xếp theo mức tự tin của mô hình. Cột `loai_loi` để nhóm tự điền loại lỗi.
- Tỉ lệ lỗi theo app, theo độ dài câu, theo số sao.
- Mô hình xếp các review 3★ vào nhãn nào.
- LDA 6 chủ đề trong review tiêu cực.

Toàn bộ số liệu được tổng hợp trong **`reports/b7_evaluation_summary.md`**.

## Bước 8 · Kiểm tra nhãn bằng tay

```bash
python src/step8_label_audit.py create   # tạo file reports/tables/b8_label_audit.csv (300 câu)
# mở file bằng Excel, điền cột nhan_tay: 0 = Tiêu cực, 1 = Tích cực, để trống nếu không rõ
python src/step8_label_audit.py score    # tính kết quả -> reports/b8_label_audit_summary.md
```

**Gán nhãn "mù":** file để điền **không có số sao**, để người gán không bị thiên kiến theo số sao.

Kết quả trả lời 3 câu hỏi:
- Nhãn lấy từ số sao sai bao nhiêu %?
- Đo bằng nhãn người, Macro F1 "thật" của mô hình là bao nhiêu?
- Nếu 2 người cùng gán độc lập (cột `nhan_tay_2`), mức đồng thuận giữa hai người (Cohen's kappa) là bao nhiêu?

---

## Những lỗi của nhóm tham khảo cần tránh

1. **Số liệu trong báo cáo không khớp dữ liệu.** Mọi con số nên lấy trực tiếp từ `reports/`.
2. **Mô tả trong báo cáo những thứ code không làm.** Cái gì đã viết trong báo cáo thì phải chỉ ra được nó nằm ở hàm nào trong code.
3. **Làm mất dấu tiếng Việt khi làm sạch.** Đã có test `test_keep_real_words` và `test_tone_position` để chặn lỗi này.
4. **Nói "dữ liệu cân bằng" khi thực tế bị lệch.** Hãy để file `b4_eda_summary.md` cho biết sự thật.
