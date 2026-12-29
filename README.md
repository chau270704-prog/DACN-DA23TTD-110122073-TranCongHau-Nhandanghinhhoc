# Nhận dạng các hình học cơ bản trong ảnh

Đồ án chuyên ngành, ngành Công nghệ thông tin.

- Sinh viên: Trần Công Hậu
- MSSV: 110122073
- Lớp: DA23TTD
- Giảng viên hướng dẫn: TS. Đoàn Phước Miền

Chương trình nhận dạng hình tròn, hình vuông, hình chữ nhật và hình tam giác từ camera hoặc ảnh tĩnh, viết bằng Python với OpenCV và NumPy.

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `Slide/` | Slide báo cáo |
| `Poster/` | Poster |
| `Thesis/` | Báo cáo đồ án |
| `Src/` | Mã nguồn |

## Hướng dẫn sử dụng

Cần Python 3.9 trở lên. Mở Terminal tại thư mục này rồi chạy:

```bash
cd Src
python3 -m pip install -r requirements.txt
python3 main.py
```

Trên Windows, thay `python3` bằng `python`.

| Việc | Lệnh |
|---|---|
| Nhận dạng bằng camera | `python3 main.py` |
| Dùng camera khác | `python3 main.py --camera 1` |
| Nhận dạng một ảnh | `python3 main.py --image anh_mau/net_den.png` |
| Kiểm thử tự động | `python3 main.py --selftest` |

Phím tắt khi chạy camera: `Q` hoặc `ESC` thoát, `M` đổi chế độ, `G` bật hoặc tắt chế độ giấy, `I` đảo cực ảnh, `D` xem ảnh nhị phân, `P` tạm dừng, `S` chụp ảnh.

Để nhận dạng tốt, đặt giấy trắng trên nền sẫm màu hơn và để camera thấy đủ bốn góc giấy. Hướng dẫn chi tiết nằm trong `Src/README.md`.
