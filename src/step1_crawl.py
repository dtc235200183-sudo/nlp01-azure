# -*- coding: utf-8 -*-
"""BƯỚC 1 – THU THẬP DỮ LIỆU review app nhà mạng (My Viettel, My VNPT, My MobiFone).

Chạy:   python src/step1_crawl.py                 (mặc định 600 review / mức sao / app)
        python src/step1_crawl.py --per-star 300  (chạy thử nhanh)

Nguồn:
  * Google Play: thư viện google-play-scraper.
  * App Store  : API RSS công khai của Apple (tối đa 10 trang x 50 = 500 review/app).

Ba điểm thiết kế (giải thích được khi bảo vệ):
  1) THU THẬP PHÂN TẦNG THEO SỐ SAO (Google Play): lấy riêng 1★, 2★, ..., 5★.
     Nếu chỉ lấy "mới nhất", review 1★ sẽ chiếm áp đảo (app nhà mạng bị chê
     nhiều) -> lớp Tích cực quá ít. Lấy theo từng mức sao giúp 2 lớp đủ mẫu.
     Hệ quả: tỉ lệ nhãn trong dữ liệu KHÔNG phản ánh tỉ lệ thật trên store ->
     phải nói rõ điều này trong báo cáo (phần hạn chế).
  2) TỐI THIỂU HÓA DỮ LIỆU (privacy by design): KHÔNG lưu tên/ảnh người dùng
     ngay từ đầu; review_id được băm SHA-256 để không truy ngược tài khoản.
  3) CHỐNG BỊ CHẶN + CHỊU LỖI: nghỉ ngẫu nhiên 1–2.5 giây giữa các request,
     thử lại tối đa 3 lần khi lỗi mạng.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # để import được "src."
from src.config import APPS, RANDOM_STATE, RAW_FILE  # noqa: E402

random.seed(RANDOM_STATE)
COLUMNS = ["review_id", "app_name", "platform", "rating", "title", "content",
           "thumbs_up", "app_version", "review_date"]


def hash_id(*parts) -> str:
    """Băm SHA-256 -> mã định danh ẩn danh, ổn định (cùng review -> cùng mã)."""
    return hashlib.sha256("||".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


def polite_sleep():
    time.sleep(random.uniform(1.0, 2.5))


def with_retry(fn, *args, retries=3, **kwargs):
    for attempt in range(1, retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # lỗi mạng, HTTP 429...
            if attempt == retries:
                raise
            wait = 3 * attempt
            print(f"    ! Lỗi '{e}'. Thử lại lần {attempt + 1} sau {wait}s...")
            time.sleep(wait)


# =========================== GOOGLE PLAY ===========================
def resolve_gp_id(name: str, cfg: dict) -> str | None:
    """Chỉ dùng mã Google Play đã ghi trong config.py, KHÔNG tự tìm theo tên.

    Bài học thực tế: tìm theo tên + nhà phát triển từng lấy nhầm review của
    My MobiFone gắn thành Saymee (cùng nhà phát triển MobiFone). Gắn nhầm app
    còn tệ hơn thiếu dữ liệu, nên bắt buộc điền mã bằng tay và kiểm tra lại.
    """
    from google_play_scraper import app as gp_app

    if not cfg.get("gp_id"):
        print(f"  [GP] {name}: CHƯA có gp_id trong config.py -> bỏ qua Google Play.\n"
              f"       Mở play.google.com, tìm '{cfg['gp_search']}', copy phần sau 'id=' "
              f"trên thanh địa chỉ, dán vào gp_id.")
        return None
    try:
        info = with_retry(gp_app, cfg["gp_id"], lang="vi", country="vn")
    except Exception as e:
        # Trang thông tin app đôi khi trả 404 dù phần review vẫn lấy được -> chỉ cảnh báo
        print(f"  [GP] {name}: không đọc được thông tin app {cfg['gp_id']} ({e}).\n"
              f"       Vẫn thử lấy review (mã này đã từng lấy được review).")
        return cfg["gp_id"]
    print(f"  [GP] {name}: {cfg['gp_id']} | tên trên store: {info['title']} | "
          f"nhà phát triển: {info['developer']}")
    if cfg["developer_kw"] not in (info.get("developer") or "").lower():
        print(f"  [GP] ⚠ Nhà phát triển không chứa '{cfg['developer_kw']}' -> kiểm tra lại mã!")
    return cfg["gp_id"]


def crawl_google_play(name: str, app_id: str, per_star: int) -> list[dict]:
    from google_play_scraper import Sort, reviews

    rows = []
    for star in (1, 2, 3, 4, 5):
        got, token = [], None
        while len(got) < per_star:
            batch, token = with_retry(
                reviews, app_id, lang="vi", country="vn", sort=Sort.NEWEST,
                count=min(200, per_star - len(got)), filter_score_with=star,
                continuation_token=token)
            got += batch
            if not batch or token is None or getattr(token, "token", 1) is None:
                break
            polite_sleep()
        for r in got:
            rows.append({
                "review_id": hash_id("gp", r.get("reviewId")),
                "app_name": name, "platform": "Google Play",
                "rating": r.get("score"), "title": "",
                "content": r.get("content"),
                "thumbs_up": r.get("thumbsUpCount", 0),
                "app_version": r.get("reviewCreatedVersion"),
                "review_date": r.get("at"),
                # CỐ Ý KHÔNG lấy: userName, userImage, replyContent
            })
        print(f"    {star}★: {len(got)} review")
    return rows


# =========================== APP STORE ===========================
RSS_URL = ("https://itunes.apple.com/vn/rss/customerreviews/page={page}/"
           "id={app_id}/sortby=mostrecent/json")
# Dạng link dự phòng (không có sortby) – một số app chỉ trả dữ liệu ở dạng này
RSS_URL_ALT = "https://itunes.apple.com/vn/rss/customerreviews/page={page}/id={app_id}/json"


def parse_appstore_page(data: dict, name: str) -> list[dict]:
    """Tách 1 trang JSON RSS thành list review (tách riêng để viết test được)."""
    entries = data.get("feed", {}).get("entry", [])
    if isinstance(entries, dict):  # trang chỉ có 1 phần tử
        entries = [entries]
    rows = []
    for e in entries:
        if "im:rating" not in e:  # phần tử mô tả app, không phải review
            continue
        rows.append({
            "review_id": hash_id("ios", e["id"]["label"]),
            "app_name": name, "platform": "App Store",
            "rating": int(e["im:rating"]["label"]),
            "title": e.get("title", {}).get("label", ""),
            "content": e.get("content", {}).get("label", ""),
            "thumbs_up": int(e.get("im:voteCount", {}).get("label", 0) or 0),
            "app_version": e.get("im:version", {}).get("label"),
            "review_date": e.get("updated", {}).get("label"),
            # CỐ Ý KHÔNG lấy: author.name, author.uri
        })
    return rows


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def crawl_app_store(name: str, ios_id: str, max_pages: int = 10) -> list[dict]:
    rows = []
    template = RSS_URL
    # Thử trang 1 với link chính; nếu rỗng thì chuyển sang link dự phòng
    try:
        if not parse_appstore_page(with_retry(_get_json, RSS_URL.format(page=1, app_id=ios_id)), name):
            print("    App Store: link chính không có review, thử link dự phòng...")
            template = RSS_URL_ALT
    except Exception as e:
        print(f"    App Store: link chính lỗi ({e}), thử link dự phòng...")
        template = RSS_URL_ALT
    for page in range(1, max_pages + 1):
        url = template.format(page=page, app_id=ios_id)
        try:
            data = with_retry(_get_json, url)
        except Exception as e:
            print(f"    App Store trang {page}: lỗi {e}, dừng")
            break
        batch = parse_appstore_page(data, name)
        if not batch:
            if page == 1:  # chẩn đoán: vì sao không có review nào?
                print("    App Store: không lấy được review. Mở 2 link sau trên trình duyệt để xem:\n"
                      f"    {RSS_URL.format(page=1, app_id=ios_id)}\n"
                      f"    {RSS_URL_ALT.format(page=1, app_id=ios_id)}")
            break
        rows += batch
        polite_sleep()
    print(f"    App Store: {len(rows)} review")
    return rows


# =========================== MAIN ===========================
def main():
    ap = argparse.ArgumentParser(description="Bước 1: thu thập review app nhà mạng")
    ap.add_argument("--per-star", type=int, default=600,
                    help="Số review tối đa cho MỖI mức sao trên Google Play, mỗi app")
    ap.add_argument("--skip-ios", action="store_true", help="Bỏ qua App Store")
    ap.add_argument("--apps", default=None,
                    help='Chỉ crawl một số app, cách nhau dấu phẩy. Vd: --apps "My MobiFone,Saymee"')
    ap.add_argument("--append", action="store_true",
                    help="Ghép thêm vào file thô đã có thay vì ghi đè (tự bỏ review trùng)")
    args = ap.parse_args()

    apps = APPS
    if args.apps:
        wanted = [a.strip() for a in args.apps.split(",")]
        unknown = [a for a in wanted if a not in APPS]
        if unknown:
            sys.exit(f"Không có app {unknown} trong config.py. Các app hiện có: {list(APPS)}")
        apps = {a: APPS[a] for a in wanted}

    all_rows = []
    for name, cfg in apps.items():
        print(f"\n=== {name} ===")
        try:
            gp_id = resolve_gp_id(name, cfg)
            if gp_id:
                all_rows += crawl_google_play(name, gp_id, args.per_star)
        except Exception as e:
            print(f"  [GP] Lỗi với {name}: {e}")
        if not args.skip_ios and cfg.get("ios_id"):
            all_rows += crawl_app_store(name, cfg["ios_id"])

    df = pd.DataFrame(all_rows, columns=COLUMNS)
    if df.empty:
        print("\n[!] Không lấy được review nào -> KHÔNG ghi file (giữ nguyên dữ liệu cũ).")
        return
    if args.apps and not args.append and RAW_FILE.exists():
        print("[!] Có --apps nhưng thiếu --append -> tự chuyển sang GHÉP THÊM để không mất dữ liệu app khác.")
        args.append = True
    if args.append and RAW_FILE.exists():
        old = pd.read_csv(RAW_FILE)
        df = pd.concat([old, df], ignore_index=True).drop_duplicates("review_id", keep="last")
        print(f"[i] Ghép với {len(old):,} review cũ")
    df.to_csv(RAW_FILE, index=False, encoding="utf-8-sig")
    print(f"\n[v] Đã lưu {len(df):,} review thô -> {RAW_FILE}")
    if len(df):
        print(df.pivot_table(index="app_name", columns="platform", values="review_id",
                             aggfunc="count", fill_value=0))
        print(df["rating"].value_counts().sort_index().rename("số review theo sao"))


if __name__ == "__main__":
    main()
