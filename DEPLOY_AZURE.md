# Deploy lên Microsoft Azure App Service (Linux, Python 3.12)

Chi phí: dùng gói **Azure for Students** ($100 credit, không cần thẻ). Gói **B1** trừ vào credit.
**Sau khi chấm điểm xong: xóa Resource Group** để không bị trừ tiếp.

## A. Chuẩn bị
1. Đăng ký Azure for Students tại https://azure.microsoft.com/free/students bằng email trường (@ictu.edu.vn).
2. Tạo repo GitHub (public hoặc private), đẩy toàn bộ thư mục này lên nhánh `main`.

## B. Tạo Web App
Azure Portal → **Create a resource** → **Web App**:

| Mục | Giá trị |
|---|---|
| Subscription | Azure for Students |
| Resource Group | Create new: `rg-nlp01` |
| Name | `nlp01-sentiment-<tên nhóm>` (phải duy nhất) |
| Publish | Code |
| Runtime stack | Python 3.12 |
| Operating System | Linux |
| Region | Southeast Asia (nếu báo lỗi "disallowed by policy" → chọn vùng khác, ví dụ East Asia) |
| Pricing plan | **Basic B1** (gói Free F1 không chạy được Streamlit) |

→ **Review + create** → **Create**, chờ khoảng 1–2 phút.

## C. Cấu hình
Web App → **Settings → Configuration** (hoặc **Environment variables** / **Configuration → General settings** tùy giao diện):
- **Startup Command**: `python -m streamlit run app.py --server.port 8000 --server.address 0.0.0.0`
- **Web sockets**: **On** (Streamlit bắt buộc dùng WebSocket)
- **Environment variables**: thêm `SCM_DO_BUILD_DURING_DEPLOYMENT` = `true`
→ **Save** → **Restart**.

## D. Kết nối GitHub (CI/CD)
Web App → **Deployment Center** → Source: **GitHub** → đăng nhập → chọn Organization / Repository / Branch `main`
→ **Save**. Azure tự tạo file `.github/workflows/main_<tên-app>.yml` trong repo và chạy GitHub Actions.
Theo dõi ở tab **Logs** (Deployment Center) hoặc tab **Actions** trên GitHub, chờ dấu ✓ xanh (khoảng 3–6 phút).

## E. Kiểm tra
- Mở `https://<tên-app>.azurewebsites.net` → app hiện tiêu đề "📶 Phân tích cảm xúc review ứng dụng nhà mạng".
- Lỗi thì xem **Monitoring → Log stream**. Các lỗi hay gặp:
  - `ModuleNotFoundError` → chưa bật `SCM_DO_BUILD_DURING_DEPLOYMENT` hoặc thiếu thư viện trong requirements.txt.
  - Trang trắng / "Connecting..." mãi → chưa bật **Web sockets**.
  - `Application Error` / timeout → kiểm tra Startup Command đúng cổng **8000**.

## F. Sau khi demo
**Resource groups → rg-nlp01 → Delete resource group** (gõ tên để xác nhận).
Kiểm tra credit còn lại ở **Cost Management** / **Education** hub.
