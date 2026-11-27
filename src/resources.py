# -*- coding: utf-8 -*-
"""Tài nguyên ngôn ngữ cho miền NHÀ MẠNG VIỄN THÔNG.

Cách bổ sung từ điển: sau khi chạy Bước 5, mở reports/tables/b5_unknown_short_tokens.csv
(các từ ngắn hay gặp, nghi là viết tắt) để tìm thêm teencode thật trong dữ liệu
của nhóm, rồi thêm vào TEENCODE bên dưới. Ghi lại quá trình này trong báo cáo.

Lưu ý về NGHĨA THEO MIỀN: trong review nhà mạng, "đk/dk" gần như luôn là
"đăng ký" (đk gói, đk 4G) chứ không phải "được" như văn nói thông thường.
Đây là lý do cần từ điển riêng cho từng lĩnh vực.
"""

TEENCODE = {
    # ---- Phủ định / khẳng định ----
    "ko": "không", "k": "không", "kh": "không", "khg": "không", "hok": "không",
    "hông": "không", "hem": "không", "kô": "không", "khong": "không", "kg": "không",
    "hk": "không", "hong": "không",
    "dc": "được", "đc": "được", "duoc": "được", "dk": "đăng ký", "đk": "đăng ký",
    "đky": "đăng ký", "dky": "đăng ký", "dangky": "đăng ký",
    "r": "rồi", "rùi": "rồi", "rầu": "rồi",
    # ---- Đại từ, hư từ ----
    "mn": "mọi người", "mng": "mọi người", "ng": "người", "vs": "với", "ms": "mới",
    "j": "gì", "z": "vậy", "v": "vậy", "dzậy": "vậy", "cx": "cũng", "cg": "cũng",
    "trc": "trước", "bh": "bây giờ", "bjo": "bây giờ", "h": "giờ", "lm": "làm",
    "bt": "bình thường", "bth": "bình thường", "bthg": "bình thường",
    "wa": "quá", "qá": "quá", "qa": "quá", "lun": "luôn", "thik": "thích",
    "iu": "yêu", "hix": "buồn", "huhu": "buồn", "ntn": "như thế nào",
    "vl": "rất", "vcl": "rất", "vkl": "rất",
    # ---- Thuật ngữ viễn thông ----
    # (Cố ý KHÔNG đưa vào: "goi" (gói/gọi?), "mang" (mạng/mang?), "song", "tt", "td"
    #  vì không dấu thì nhập nhằng nghĩa -> thay sai còn tệ hơn không thay.)
    "tb": "thuê bao", "tbao": "thuê bao", "sđt": "số điện thoại", "sdt": "số điện thoại",
    "đt": "điện thoại", "dt": "điện thoại", "tkc": "tài khoản chính", "tkp": "tài khoản phụ",
    "tk": "tài khoản", "stk": "số tài khoản", "km": "khuyến mãi", "kmai": "khuyến mãi", "kmãi": "khuyến mãi",
    "dv": "dịch vụ", "cskh": "chăm sóc khách hàng", "tđ": "tổng đài",
    "nv": "nhân viên", "gc": "gói cước", "cuoc": "cước", "nap": "nạp",
    "mk": "mật khẩu", "pass": "mật khẩu", "dn": "đăng nhập", "đn": "đăng nhập",
    "login": "đăng nhập", "ck": "chuyển khoản", "hđ": "hợp đồng",
    "ud": "ứng dụng", "app": "ứng dụng", "ap": "ứng dụng", "apps": "ứng dụng",
    "wifi": "wifi", "wf": "wifi", "net": "mạng",
    "vina": "vinaphone", "mobi": "mobifone", "vt": "viettel", "vtel": "viettel",
    # ---- Bổ sung sau khi soi dữ liệu thật (b5_unknown_short_tokens.csv) ----
    "t": "tôi", "b": "bạn", "nx": "nữa", "chx": "chưa", "sd": "sử dụng", "nt": "nhắn tin",
    "qc": "quảng cáo", "đb": "đặc biệt", "lmj": "làm gì", "vd": "ví dụ", "sp": "sản phẩm",
    "cccd": "căn cước", "ib": "nhắn tin", "rep": "phản hồi",
    # Đợt 2 – lấy từ b5_unknown_short_tokens.csv trên dữ liệu NHÀ MẠNG của nhóm
    "cmnd": "chứng minh nhân dân", "cmt": "chứng minh thư", "tttb": "thông tin thuê bao",
    "tn": "tin nhắn", "sv": "sinh viên", "mxh": "mạng xã hội", "ktv": "kỹ thuật viên",
    "ns": "nói", "xg": "xong", "đx": "được", "fb": "facebook", "tv": "tivi",
    # Chửi tục -> 1 token chung: tín hiệu tiêu cực rất mạnh, gộp lại để không bị phân tán
    "cc": "toktuc", "đm": "toktuc", "dm": "toktuc", "dcm": "toktuc", "đcm": "toktuc",
    "cl": "toktuc", "clm": "toktuc", "cmm": "toktuc", "đmm": "toktuc", "dmm": "toktuc", "qq": "toktuc",
    # ---- Từ tiếng Anh hay xen vào ----
    "update": "cập nhật", "up": "cập nhật", "lag": "giật", "lác": "giật", "bug": "lỗi",
    "error": "lỗi", "err": "lỗi", "crash": "văng", "load": "tải", "loading": "tải",
    "ok": "ok", "oke": "ok", "okie": "ok", "oki": "ok", "okela": "ok", "okay": "ok",
    "good": "tốt", "nice": "tốt", "great": "tuyệt", "bad": "tệ", "tot": "tốt",
    "tuyet": "tuyệt", "te": "tệ", "very": "rất", "fix": "sửa", "support": "hỗ trợ",
}

# Từ phủ định: nối với từ ngay sau -> "không_được", "chưa_nhận".
NEGATIONS = {"không", "chẳng", "chả", "chưa", "đừng", "chớ"}

# Từ dừng CÓ KIỂM SOÁT cho bài toán cảm xúc.
# CỐ Ý GIỮ LẠI (không nằm trong danh sách):
#   - phủ định: không, chẳng, chưa, đừng
#   - mức độ  : rất, quá, lắm, cực, hơi, khá
#   - tương phản: nhưng, tuy, mà_lại (đổi hướng cảm xúc trong câu)
#   - "bị", "mất": mang sắc thái tiêu cực trong miền viễn thông (bị trừ tiền, mất sóng)
STOPWORDS = {
    "và", "là", "của", "có_thể", "cho", "các", "những", "này", "đó", "kia", "thì", "mà",
    "ở", "tại", "với", "từ", "trong", "khi", "nên", "để", "cũng", "thế", "vậy", "đây",
    "nhé", "nha", "nhá", "ạ", "à", "ơi", "ah", "ạh", "hả", "nhỉ", "đấy", "ấy", "luôn",
    "tôi", "mình", "em", "anh", "chị", "bạn", "mọi_người", "người", "ad", "admin",
    "một", "cái", "con", "chiếc", "việc", "lúc", "nào", "ra", "vào", "lên", "xuống",
    "đi", "đến", "lại", "nữa", "thôi", "vì", "do", "bởi", "hay", "hoặc", "nếu", "như",
    "đã", "đang", "sẽ", "rồi", "vẫn", "còn", "chỉ", "thấy", "biết", "nói", "cả",
    # Từ quá phổ biến trong miền, không mang cảm xúc
    "ứng_dụng", "app",
    # Tên thương hiệu: bỏ để mô hình học CẢM XÚC chứ không học "app nào bị chê nhiều"
    "my", "viettel", "vnpt", "vinaphone", "mobifone", "my_viettel", "my_vnpt",
    "saymee", "fpt", "hi_fpt", "hi",
}

POS_EMOJI = set("😀😃😄😁😆😊😍🥰😘😻👍👏💯❤♥💕💖💗🤩🙂☺😉🎉🌟⭐✨💪🙏👌😎🥳")
NEG_EMOJI = set("😡😠🤬😞😔😢😭😤👎💩😒🙁☹😩😫🤮😑😐🤦😓😥😰😱💔🙄😖😣")
POS_EMOTICONS = [":)))", ":))", ":)", ":d", "=))", "=)", ":>", "<3", "^^", "^_^", ":p"]
NEG_EMOTICONS = [":(((", ":((", ":(", "-_-", ":'(", "=((", ":<", ":/"]
