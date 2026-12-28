# Nhận dạng các hình học cơ bản trong ảnh

Đồ án chuyên ngành – Trần Công Hậu. GVHD: TS. Đoàn Phước Miền.

Chương trình nhận dạng **hình tròn, hình vuông, hình chữ nhật, hình tam giác** từ camera hoặc ảnh tĩnh,
viết bằng Python với OpenCV và NumPy.

## Cài đặt

Cần Python 3.9 trở lên.

```bash
python3 -m pip install -r requirements.txt
```

## Chạy

Trong VS Code: mở **Run and Debug** (⇧⌘D), chọn một mục rồi bấm F5. Hoặc dùng Terminal:

| Việc | Lệnh |
|---|---|
| Camera | `python3 main.py` (camera khác: `--camera 1`) |
| Một ảnh | `python3 main.py --image anh_mau/net_den.png` |
| Kiểm thử tự động (Bảng 4.1) | `python3 main.py --selftest` |
| So sánh trên cùng bộ ảnh (Bảng 4.3) | `python3 so_sanh_cung_anh.py` |
| Đánh giá ảnh chụp thật | `python3 danh_gia.py` |
| Đo tốc độ | `python3 do_fps.py` (kèm camera: `--camera 0`) |
| So sánh trước/sau cải tiến camera (cảnh giả lập) | `python3 mo_phong_camera.py` (bản cũ: `--code ban_cu/main.py`) |
| Kiểm thử mã nguồn | `python3 -m unittest discover -s tests -t . -v` |

Phím khi chạy camera: `q`/`ESC` thoát, `m` đổi chế độ, `g` bật/tắt chế độ giấy, `i` đảo cực, `d` ảnh nhị phân, `p` tạm dừng, `s` chụp.
Ở cửa sổ ảnh tĩnh, bấm một phím bất kỳ để đóng.

### Chế độ giấy (mặc định bật khi dùng camera)

Chương trình tìm các tờ giấy (tối đa 3 tờ), nắn thẳng phối cảnh rồi nhận **mọi** hình tròn, vuông, chữ nhật,
tam giác trên đó, kể cả hình nhỏ, hình lồng nhau, chạm nhau hoặc chồng nét. Khi tìm thấy, giấy có viền màu
xanh ngọc và góc trên bên trái ghi `GIAY x1`, `GIAY x2`...

Hình nằm ngoài tờ giấy không được xét; muốn nhận cả vật xung quanh thì bấm `g`. Để dùng tốt:

- Đặt giấy trắng trên nền sẫm màu hơn, thấy **đủ bốn góc** trong khung hình, không chạm mép.
- Vẽ cách mép giấy ít nhất 1 cm, bằng bút đậm, nét khép kín; tránh bóng đèn lóa trên giấy.

Nếu ghi `chua thay giay`, chương trình nhận dạng trên toàn khung hình như thường, nên đồ vật xung quanh cũng có thể
bị nhận là hình. Muốn đưa vật thật hoặc màn hình điện thoại ra trước camera thì bấm `g` để tắt.

Nếu macOS không mở được camera: **Cài đặt hệ thống → Quyền riêng tư & Bảo mật → Camera**, bật cho
Visual Studio Code, rồi mở lại VS Code.

## Đánh giá trên ảnh chụp thật

1. Chép ảnh vào `anh_that/`.
2. Thêm mỗi ảnh một dòng trong `anh_that/nhan.csv`, ghi **số hình** từng loại có trong ảnh:

   ```csv
   tep,hinh_tron,hinh_vuong,hinh_chu_nhat,tam_giac
   giay_1.jpg,1,1,0,2
   ban_tay.jpg,0,0,0,0
   ```
3. Chạy `python3 danh_gia.py`. Ảnh kết quả và `chi_tiet.csv` nằm trong `ket_qua/anh_that/`.

Công cụ so **số lượng** từng loại, không so vị trí, nên hãy xem lại ảnh kết quả trước khi đưa số vào báo cáo.

## Cấu trúc

| Tệp | Nội dung |
|---|---|
| `main.py` | Chương trình chính (giống hệt Phụ lục F của báo cáo) |
| `so_sanh_cung_anh.py` | So sánh ba chế độ trên cùng bộ ảnh, 5 hạt giống |
| `danh_gia.py` | Đếm đúng / bỏ sót / thừa trên ảnh đã gán nhãn |
| `do_fps.py` | Đo thời gian xử lý từng chế độ |
| `mo_phong_camera.py` | Sinh cảnh camera giả lập, đếm số hình nhận đúng (Bảng 4.4, 4.5) |
| `ban_cu/main.py` | Phiên bản trước cải tiến, chỉ dùng để so sánh |
| `tao_anh_mau.py` | Sinh lại ảnh trong `anh_mau/` |
| `tests/` | Kiểm thử mã nguồn |

## Các bước xử lý

Ảnh xám → làm mờ Gaussian 7×7 → mặt nạ nhị phân (Auto, Otsu hoặc Canny) → đóng/mở → tìm đường viền →
bao lồi → độ khớp với chữ nhật, tam giác, hình tròn bao nhỏ nhất → chọn nhãn hoặc bỏ qua.
Với camera, nhãn được bỏ phiếu qua 9 khung hình gần nhất.

## Hạn chế

- Bỏ qua hình chạm mép ảnh; hình chồng lên nhau đôi khi bị sót, nhất là tam giác; hình tô màu dính
  vào nhau bị coi là một khối.
- Đa giác từ 7 cạnh trở lên vẽ nhỏ có thể bị nhận thành hình tròn.
- Khi không thấy đủ bốn góc tờ giấy, hình chụp quá nghiêng có thể bị bỏ sót hoặc nhận nhầm.
- Số liệu kiểm thử tự động đo trên ảnh giả lập, không phải độ chính xác trên ảnh chụp thật.
