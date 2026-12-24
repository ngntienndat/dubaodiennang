# Prophet 1.6.0: bản chạy trên Windows

Bản sao của [facebook/prophet](https://github.com/facebook/prophet) (giấy phép MIT, xem [LICENSE](LICENSE)), chỉnh để cài được trên Windows x64 với Python 3.12 mà không cần trình biên dịch C++.

## Cài đặt

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

Script tạo `.venv`, cài thư viện theo phiên bản trong `requirements-lock.txt`, và tải model Stan đã biên dịch từ wheel chính thức nếu máy chưa có.

## Sử dụng

Chạy các lệnh từ thư mục gốc của dự án:

```powershell
.\.venv\Scripts\python.exe notebooks\demo.py          # dự báo mẫu, lưu ra forecast.png
.\.venv\Scripts\jupyter-lab.exe notebooks             # 11 notebook hướng dẫn
.\.venv\Scripts\python.exe -m pytest python           # test; thêm --test-slow để chạy cả test chậm
```

## Web demo

Cài Streamlit (chỉ cần một lần cho mỗi lần tạo lại `.venv`):

```powershell
.\.venv\Scripts\python.exe -m pip install -c requirements-lock.txt streamlit
```

Chạy, rồi mở <http://localhost:8501>. Nhấn `Ctrl+C` trong terminal để tắt:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Khác với bản gốc

- `python/setup.py`: dùng model đã biên dịch trong `python/prophet/stan_model` nếu có. Sau khi sửa `python/stan/prophet.stan`, đặt `PROPHET_FORCE_BUILD=1` rồi cài lại để biên dịch từ mã nguồn (sẽ tải RTools và CmdStan).
- `notebooks/`: đọc dữ liệu trong `examples/` thay vì tải từ mạng; bỏ qua các ô R khi chưa có `rpy2`; đổi `freq='H'` thành `'h'` cho pandas 3.
- `python/prophet/tests/test_prophet.py`: sửa điều kiện bị viết ngược trong `test_fit_predict_sampling`.
- Thêm `setup.ps1`, `requirements-lock.txt` và file này.

## Phần R

Thư mục `R/` là mã nguồn đầy đủ của gói R. Muốn dùng cần cài thêm [R](https://cran.r-project.org/) và RTools.
