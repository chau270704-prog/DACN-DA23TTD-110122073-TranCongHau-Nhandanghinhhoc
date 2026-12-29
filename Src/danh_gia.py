# -*- coding: utf-8 -*-
"""
Đo số hình nhận đúng, bỏ sót, nhận thừa của ba chế độ trên một thư mục ảnh đã gán nhãn.

    python danh_gia.py                  # ảnh chụp thật trong anh_that/
    python danh_gia.py --thu-muc anh_mau

Thư mục cần có nhan.csv: tep,hinh_tron,hinh_vuong,hinh_chu_nhat,tam_giac
(mỗi cột là SỐ hình loại đó có trong ảnh; ảnh chỉ có vật gây nhiễu thì ghi 0).
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2

import main as nhan_dang

GOC = Path(__file__).parent
COT = {"hinh_tron": "Hinh tron", "hinh_vuong": "Hinh vuong",
       "hinh_chu_nhat": "Hinh chu nhat", "tam_giac": "Tam giac"}


def doc_nhan(thu_muc):
    tep_nhan = thu_muc / "nhan.csv"
    if not tep_nhan.exists():
        raise ValueError(f"Không thấy {tep_nhan}")
    ds = []
    with open(tep_nhan, encoding="utf-8-sig", newline="") as f:
        doc = csv.DictReader(f)
        thieu = {"tep", *COT} - set(doc.fieldnames or [])
        if thieu:
            raise ValueError(f"nhan.csv thiếu cột: {', '.join(sorted(thieu))}")
        for i, dong in enumerate(doc, 2):
            if not (dong["tep"] or "").strip():
                continue
            try:
                so = Counter({ten: int(dong[cot] or 0) for cot, ten in COT.items()})
            except ValueError:
                raise ValueError(f"nhan.csv dòng {i}: số lượng hình phải là số nguyên") from None
            ds.append((dong["tep"].strip(), so))
    return ds


def so_khop(that, doan):
    """So số lượng từng loại. Trả về (đúng, bỏ sót, thừa). Nhận nhầm loại tính 1 sót + 1 thừa."""
    dung = sum((that & doan).values())
    return dung, sum(that.values()) - dung, sum(doan.values()) - dung


def main():
    ap = argparse.ArgumentParser(description="Đánh giá trên thư mục ảnh đã gán nhãn")
    ap.add_argument("--thu-muc", type=Path, default=GOC / "anh_that")
    args = ap.parse_args()
    try:
        ds = doc_nhan(args.thu_muc)
    except ValueError as loi:
        sys.exit(f"Lỗi: {loi}")
    if not ds:
        sys.exit(f"{args.thu_muc}/nhan.csv chưa có ảnh nào. Xem hướng dẫn trong README.md.")

    anh = {}
    for tep, _ in ds:
        anh[tep] = cv2.imread(str(args.thu_muc / tep))
        if anh[tep] is None:
            sys.exit(f"Lỗi: không đọc được ảnh {args.thu_muc / tep}")

    ra = GOC / "ket_qua" / args.thu_muc.resolve().name
    ra.mkdir(parents=True, exist_ok=True)
    chi_tiet = []
    print(f"{len(ds)} ảnh, {sum(sum(s.values()) for _, s in ds)} hình cần nhận\n")
    print(f"{'Chế độ':8}{'Đúng':>7}{'Bỏ sót':>9}{'Thừa':>7}{'Ảnh đúng hoàn toàn':>22}")
    for i, che_do in enumerate(nhan_dang.CAC_CHE_DO):
        cfg = nhan_dang.tao_cfg()
        cfg["che_do"] = i
        tong, anh_dung = [0, 0, 0], 0
        for tep, that in ds:
            dets, _ = nhan_dang.phat_hien(anh[tep], cfg)
            kq = so_khop(that, Counter(d["ten"] for d in dets))
            tong = [a + b for a, b in zip(tong, kq)]
            anh_dung += kq[1] == kq[2] == 0
            chi_tiet.append([tep, che_do, *kq])
            hien = anh[tep].copy()
            for d in dets:
                nhan_dang.ve_mot_hinh(hien, d, d["ten"])
            cv2.imwrite(str(ra / f"{Path(tep).stem}_{che_do}.png"), hien)
        print(f"{che_do:8}{tong[0]:7}{tong[1]:9}{tong[2]:7}{f'{anh_dung}/{len(ds)}':>22}")

    with open(ra / "chi_tiet.csv", "w", newline="", encoding="utf-8-sig") as f:
        ghi = csv.writer(f)
        ghi.writerow(["tep", "che_do", "dung", "bo_sot", "thua"])
        ghi.writerows(chi_tiet)
    print(f"\nẢnh kết quả và chi_tiet.csv: {ra}")


if __name__ == "__main__":
    main()
