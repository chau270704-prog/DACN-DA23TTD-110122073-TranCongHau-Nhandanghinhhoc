# -*- coding: utf-8 -*-
"""
So sánh ba chế độ trên CÙNG một bộ 360 ảnh, lặp với 5 hạt giống (Bảng 4.3 trong báo cáo).
Chạy: python so_sanh_cung_anh.py
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import main as nhan_dang

HAT_GIONG = (2024, 1, 2, 3, 4)
CAN_NHAN = ["Hinh tron", "Hinh vuong", "Hinh chu nhat", "Tam giac"]
PHAI_BO = ["Elip", "Ngu giac", "Luc giac", "Hinh thoi", "Ngoi sao"]


def chay(hat_giong, so_lan=40):
    """Trả về [(số ảnh đúng, các lỗi)] cho từng chế độ."""
    ket_qua = []
    for i in range(len(nhan_dang.CAC_CHE_DO)):
        rng = np.random.default_rng(hat_giong)  # tạo lại để chế độ nào cũng nhận cùng bộ ảnh
        cfg = nhan_dang.tao_cfg()
        cfg["che_do"] = i
        dung, loi = 0, Counter()
        for loai in CAN_NHAN + PHAI_BO:
            for t in range(so_lan):
                dets, _ = nhan_dang.phat_hien(nhan_dang._hinh_gia(loai, rng, nen_toi=t % 4 == 3), cfg)
                doan = dets[0]["ten"] if dets else None
                if doan == (loai if loai in CAN_NHAN else None):
                    dung += 1
                else:
                    loi[f"{loai} -> {doan or 'bo sot'}"] += 1
        ket_qua.append((dung, loi))
    return ket_qua


def main():
    with ProcessPoolExecutor(max_workers=3) as ex:
        tat_ca = list(ex.map(chay, HAT_GIONG))
    print(f"{'Hạt giống':12}" + "".join(f"{c:>8}" for c in nhan_dang.CAC_CHE_DO))
    for hat, kq in zip(HAT_GIONG, tat_ca):
        print(f"{hat:<12}" + "".join(f"{dung:8}" for dung, _ in kq))
    tong_anh = 360 * len(HAT_GIONG)
    tong = [sum(kq[i][0] for kq in tat_ca) for i in range(len(nhan_dang.CAC_CHE_DO))]
    print(f"{'Tổng':12}" + "".join(f"{t:8}" for t in tong) + f"   / {tong_anh}")
    print(f"{'Tỷ lệ':12}" + "".join(f"{100 * t / tong_anh:7.1f}%" for t in tong))
    for i, che_do in enumerate(nhan_dang.CAC_CHE_DO):
        loi = sum((kq[i][1] for kq in tat_ca), Counter())
        if loi:
            print(f"\nLỗi của {che_do}: " + ", ".join(f"{k}: {v}" for k, v in loi.most_common()))


if __name__ == "__main__":
    main()
