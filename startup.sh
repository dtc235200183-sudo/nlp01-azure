#!/bin/bash
# Lệnh khởi động cho Azure App Service (Linux, Python 3.12).
# App Service chỉ mở cổng 8000 cho container Python -> Streamlit phải nghe ở cổng 8000.
python -m streamlit run app.py --server.port 8000 --server.address 0.0.0.0
