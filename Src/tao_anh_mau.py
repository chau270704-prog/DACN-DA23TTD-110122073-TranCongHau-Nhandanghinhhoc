# -*- coding: utf-8 -*-
"""Tạo ảnh mẫu trong anh_mau/ và file nhãn đi kèm. Chạy: python tao_anh_mau.py"""
import csv
from pathlib import Path

import cv2
import numpy as np

THU_MUC = Path(__file__).parent / "anh_mau"
COT = ["tep", "hinh_tron", "hinh_vuong", "hinh_chu_nhat", "tam_giac"]


def giay(mau=(245, 245, 245)):
    return np.full((720, 960, 3), mau, np.uint8)


def da_giac(anh, diem, mau, day):
    diem = np.array(diem, np.int32)
    if day < 0:
        cv2.fillPoly(anh, [diem], mau, cv2.LINE_AA)
    else:
        cv2.polylines(anh, [diem], True, mau, day, cv2.LINE_AA)


def bon_hinh(anh, mau, day):
    """Mỗi loại một hình, `mau` là danh sách bốn màu BGR."""
    cv2.circle(anh, (240, 190), 110, mau[0], day, cv2.LINE_AA)
    da_giac(anh, [(610, 85), (820, 85), (820, 295), (610, 295)], mau[1], day)
    da_giac(anh, [(90, 440), (400, 440), (400, 620), (90, 620)], mau[2], day)
    da_giac(anh, [(715, 410), (850, 640), (580, 640)], mau[3], day)
    return anh


def bong_do(anh):
    """Giảm sáng dần từ trái sang phải, giống giấy bị che một bên."""
    he_so = np.linspace(1.0, 0.55, anh.shape[1])[None, :, None]
    return np.clip(anh * he_so, 0, 255).astype(np.uint8)


def hinh_gay_nhieu(anh):
    """Các hình ngoài phạm vi đề tài: chương trình phải bỏ qua."""
    den = (30, 30, 30)
    cv2.ellipse(anh, (240, 190), (150, 75), 20, 0, 360, den, 5, cv2.LINE_AA)
    for tam, canh in (((715, 190), 5), ((240, 530), 6)):
        goc = np.arange(canh) * 2 * np.pi / canh - np.pi / 2
        da_giac(anh, [(tam[0] + 115 * np.cos(g), tam[1] + 115 * np.sin(g)) for g in goc], den, 5)
    goc = np.arange(10) * np.pi / 5 - np.pi / 2
    da_giac(anh, [(715 + r * np.cos(g), 530 + r * np.sin(g))
                  for g, r in zip(goc, [125, 52] * 5)], den, 5)
    return anh


def main():
    den, trang = [(30, 30, 30)] * 4, [(235, 235, 235)] * 4
    nhieu_mau = [(60, 60, 220), (60, 170, 60), (210, 110, 40), (0, 140, 245)]
    bo_anh = [
        ("net_den.png", bon_hinh(giay(), den, 5), (1, 1, 1, 1)),
        ("to_mau.png", bon_hinh(giay(), nhieu_mau, -1), (1, 1, 1, 1)),
        ("nen_toi.png", bon_hinh(giay((35, 35, 35)), trang, 5), (1, 1, 1, 1)),
        ("bong_do.png", bong_do(bon_hinh(giay(), den, 5)), (1, 1, 1, 1)),
        ("hinh_gay_nhieu.png", hinh_gay_nhieu(giay()), (0, 0, 0, 0)),
    ]
    THU_MUC.mkdir(exist_ok=True)
    with open(THU_MUC / "nhan.csv", "w", newline="", encoding="utf-8") as f:
        ghi = csv.writer(f)
        ghi.writerow(COT)
        for ten, anh, so_hinh in bo_anh:
            cv2.imwrite(str(THU_MUC / ten), anh)
            ghi.writerow([ten, *so_hinh])
    print(f"Đã tạo {len(bo_anh)} ảnh và nhan.csv trong {THU_MUC}")


if __name__ == "__main__":
    main()
