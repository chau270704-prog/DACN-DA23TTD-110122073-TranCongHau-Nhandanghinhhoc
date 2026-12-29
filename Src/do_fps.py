# -*- coding: utf-8 -*-
"""
Đo tốc độ xử lý của từng chế độ ở hai độ phân giải.

    python do_fps.py              # chỉ đo thuật toán, trên khung hình giả lập
    python do_fps.py --camera 0   # đo cả thời gian đọc camera

Không tính thời gian vẽ và hiển thị cửa sổ, nên số đo cao hơn FPS ghi trên giao diện.
"""
import argparse
import sys
import time

import cv2
import numpy as np

import main as nhan_dang


def khung_gia_lap(rong, cao):
    rng = np.random.default_rng(0)
    return [cv2.resize(nhan_dang._hinh_gia(loai, rng), (rong, cao)) for loai in nhan_dang.MAU]


def do(lay_khung, cfg, so_khung):
    for i in range(3):  # chạy nóng máy, không tính vào kết quả
        nhan_dang.phat_hien(lay_khung(i), cfg)
    ms = []
    for i in range(so_khung):
        t = time.perf_counter()
        nhan_dang.phat_hien(lay_khung(i), cfg)
        ms.append((time.perf_counter() - t) * 1000)
    return np.array(ms)


def main():
    ap = argparse.ArgumentParser(description="Đo tốc độ xử lý")
    ap.add_argument("--camera", type=int, help="chỉ số camera; bỏ trống để dùng ảnh giả lập")
    ap.add_argument("--so-khung", type=int, default=60)
    args = ap.parse_args()
    if args.so_khung < 1:
        ap.error("--so-khung phải từ 1 trở lên")

    print(f"{'Kích thước':14}{'Chế độ':10}{'TB (ms)':>9}{'P95 (ms)':>10}{'FPS':>8}")
    for rong, cao in ((640, 480), (1280, 720)):
        cap = None
        if args.camera is None:
            khung = khung_gia_lap(rong, cao)
            lay = lambda i: khung[i % len(khung)]
        else:
            cap = nhan_dang.mo_camera(args.camera, rong, cao)
            if cap is None:
                sys.exit(1)

            def lay(_):
                ok, anh = cap.read()
                if not ok:
                    sys.exit("Lỗi: mất tín hiệu camera.")
                return anh
            cao, rong = lay(0).shape[:2]  # camera có thể không nhận kích thước yêu cầu
        try:
            for i, che_do in enumerate(nhan_dang.CAC_CHE_DO):
                cfg = nhan_dang.tao_cfg()
                cfg["che_do"] = i
                ms = do(lay, cfg, args.so_khung)
                print(f"{f'{rong}x{cao}':14}{che_do:10}{ms.mean():9.1f}"
                      f"{np.percentile(ms, 95):10.1f}{1000 / ms.mean():8.1f}")
        finally:
            if cap is not None:
                cap.release()


if __name__ == "__main__":
    main()
