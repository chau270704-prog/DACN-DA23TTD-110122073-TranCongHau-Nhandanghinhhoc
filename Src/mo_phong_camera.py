# -*- coding: utf-8 -*-
"""
Đo khả năng nhận dạng trên cảnh camera GIẢ LẬP (tờ giấy trên bàn, chụp nghiêng, bóng đổ, nhiễu, nét vẽ tay).
Số liệu của Bảng 4.4 và 4.5 trong báo cáo lấy từ tệp này. Đây không phải kết quả trên ảnh chụp thật.

    python mo_phong_camera.py                          # chương trình hiện tại
    python mo_phong_camera.py --code ban_cu/main.py    # bản trước khi cải tiến camera
    python mo_phong_camera.py --luu ket_qua/mo_phong   # lưu thêm ảnh ví dụ
"""
import argparse
import importlib.util
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

W, H = 1280, 720
CAN_NHAN = ["Tam giac", "Hinh vuong", "Hinh chu nhat", "Hinh tron"]
GAY_NHIEU = ["Elip", "Ngu giac", "Luc giac"]
DEN = (45, 45, 45)
BANG_MAU = [(50, 50, 210), (60, 160, 50), (200, 90, 30), (20, 130, 235), (150, 50, 150), (60, 200, 235)]
nd = None  # chương trình đang được đo


def nap(duong_dan):
    global nd
    spec = importlib.util.spec_from_file_location("chuong_trinh", duong_dan)
    nd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nd)
    cv2.setNumThreads(2)


def nhan(anh):
    cfg = nd.tao_cfg()
    if hasattr(nd, "nhan_khung"):
        return nd.nhan_khung(anh, nd.tim_cac_giay(anh), cfg)[0]
    return nd.phat_hien(anh, cfg)[0]


# ----------------------------- VẼ -----------------------------
def dinh_hinh(loai, r, goc):
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    if loai == "Hinh tron":
        p = np.c_[np.cos(t), np.sin(t)]
    elif loai == "Elip":
        p = np.c_[np.cos(t), 0.6 * np.sin(t)]
    elif loai == "Hinh vuong":
        p = np.array([(.75, .75), (-.75, .75), (-.75, -.75), (.75, -.75)])
    elif loai == "Hinh chu nhat":
        p = np.array([(.95, .5), (-.95, .5), (-.95, -.5), (.95, -.5)])
    elif loai == "Tam giac":
        p = np.array([(0, -1), (.9, .65), (-.9, .65)])
    else:
        t = np.arange({"Ngu giac": 5, "Luc giac": 6}[loai]) * 2 * np.pi / {"Ngu giac": 5, "Luc giac": 6}[loai]
        p = np.c_[np.cos(t), np.sin(t)]
    c, s = math.cos(goc), math.sin(goc)
    return p * r @ np.array([[c, s], [-s, c]])


def ve(anh, p, mau, day, rng, run=0.006):
    """Vẽ hình với nét hơi run; day < 0 là tô kín."""
    r, f, n, q = np.abs(p - p.mean(0)).max(), rng.uniform(0, 6.28, 4), len(p) * 10, []
    for i in range(n):
        a, b = p[i // 10], p[(i // 10 + 1) % len(p)]
        u = 2 * np.pi * i / n
        q.append(a + (b - a) * (i % 10) / 10 + run * r * np.array(
            [math.sin(3 * u + f[0]) + .6 * math.sin(7 * u + f[1]), math.sin(4 * u + f[2]) + .6 * math.sin(6 * u + f[3])]))
    q = [np.round(np.array(q) * 8).astype(np.int32)]
    if day < 0:
        cv2.fillPoly(anh, q, mau, cv2.LINE_AA, 3)
    else:
        cv2.polylines(anh, q, True, mau, day, cv2.LINE_AA, 3)


def chup(giay, nen, nghieng, rng, ti_le):
    """Đặt tờ giấy lên bàn rồi chiếu phối cảnh như nhìn từ camera. Trả về (ảnh, ma trận)."""
    h, w = giay.shape[:2]
    a, xoay = math.radians(nghieng), rng.uniform(-.15, .15)
    dich = []
    for x, y in np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [w * ti_le / 2, h * ti_le / 2]:
        x, y = x * math.cos(xoay) - y * math.sin(xoay), x * math.sin(xoay) + y * math.cos(xoay)
        z = 1100 - y * math.sin(a)
        dich.append((W / 2 + 1100 * x / z, H / 2 + 1100 * y * math.cos(a) / z))
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(dich))
    anh = nen.copy()
    cv2.warpPerspective(giay, M, (W, H), dst=anh, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_TRANSPARENT)
    return anh, M


def hu_hong(anh, rng):
    anh = anh * np.linspace(rng.uniform(.65, 1), 1, W)[None, :, None] + rng.normal(0, 4, anh.shape)
    return cv2.GaussianBlur(np.clip(anh, 0, 255).astype(np.uint8), (5, 5), 0)


def to_giay(rng, w=1018, h=720):
    return np.full((h, w, 3), int(rng.integers(215, 245)), np.uint8)


# ------------------------- NHIỀU HÌNH -------------------------
KIEU_NHIEU = ["4 hình", "12 hình", "24 hình nhỏ", "12 hình tô màu", "lồng nhau", "chạm nhau", "chồng nét", "hai tờ giấy"]


def canh_nhieu(kieu, rng):
    """Trả về (ảnh, danh sách (loại, tâm))."""
    giay, that = to_giay(rng), []

    def luoi(anh, cot, hang, r, day, x0=0, y0=0, w=None, h=None):
        w, h = w or anh.shape[1], h or anh.shape[0]
        ds = [CAN_NHAN[i % 4] for i in range(cot * hang)]
        rng.shuffle(ds)
        for i, loai in enumerate(ds):
            c = np.array([x0 + (i % cot + .5) * w / cot, y0 + (i // cot + .5) * h / hang]) + rng.uniform(-5, 5, 2)
            mau = BANG_MAU[int(rng.integers(len(BANG_MAU)))] if day < 0 else DEN
            ve(anh, dinh_hinh(loai, r * rng.uniform(.8, 1), rng.uniform(0, 6.28)) + c, mau, day, rng)
            that.append((loai, c))

    def dat(loai, r, x, y, day=6):
        c = np.array([x, y], float)
        ve(giay, dinh_hinh(loai, r, 0) + c, DEN, day, rng)
        that.append((loai, c))

    nen = np.full((H, W, 3), (75, 95, 115), np.uint8)
    if kieu == "hai tờ giấy":
        for x in (60, 680):
            cv2.rectangle(nen, (x, 120), (x + 540, 600), (235, 235, 235), -1)
            luoi(nen, 2, 2, 95, 6, x + 10, 130, 520, 460)
        return hu_hong(nen, rng), that
    if kieu == "4 hình":
        luoi(giay, 2, 2, 130, 7)
    elif kieu == "12 hình":
        luoi(giay, 4, 3, 95, 6)
    elif kieu == "24 hình nhỏ":
        luoi(giay, 6, 4, 68, 5)
    elif kieu == "12 hình tô màu":
        luoi(giay, 4, 3, 100, -1)
    elif kieu == "lồng nhau":
        a, b = rng.permutation(4)[:2]
        dat(CAN_NHAN[a], 230, 270, 360, 7)
        dat(CAN_NHAN[b], 75, 270, 360, 7)
        dat("Hinh vuong", 260, 750, 360)
        dat("Hinh tron", 165, 750, 360)
    elif kieu == "chạm nhau":
        for y in (190, 530):
            for i, k in enumerate(rng.permutation(4)):
                dat(CAN_NHAN[k], 110, 190 + i * 212, y)
    elif kieu == "chồng nét":
        for x, y in ((260, 190), (760, 190), (260, 530), (760, 530)):
            a, b = rng.permutation(4)[:2]
            dat(CAN_NHAN[a], 110, x - 60, y)
            dat(CAN_NHAN[b], 110, x + 60, y)
    anh, M = chup(giay, nen, rng.uniform(0, 25), rng, .82)
    return hu_hong(anh, rng), [(k, cv2.perspectiveTransform(np.float32([[c]]), M)[0, 0]) for k, c in that]


def do_nhieu(viec):
    kieu, hat, so_canh = viec
    dung = tong = thua = 0
    for j in range(so_canh):
        anh, that = canh_nhieu(kieu, np.random.default_rng([hat, j]))
        con = list(nhan(anh))
        tong += len(that)
        for loai, c in that:
            k = next((i for i, d in enumerate(con) if d["ten"] == loai
                      and math.hypot(d["tam"][0] - c[0], d["tam"][1] - c[1]) < 28), None)
            if k is not None:
                dung += 1
                con.pop(k)
        thua += len(con)
    return kieu, dung, tong, thua


# -------------------------- MỘT HÌNH --------------------------
# tên: (góc nghiêng, bề dày nét, độ run, nền lộn xộn, cỡ hình)
KIEU_MOT = {"chụp thẳng": (0, 8, .005, False, 1), "nghiêng 25°": (25, 8, .005, False, 1),
            "nghiêng 40°": (40, 8, .005, False, 1), "nét run tay": (10, 8, .018, False, 1),
            "nét mảnh": (10, 4, .005, False, 1), "nền lộn xộn": (10, 8, .005, True, 1)}


def canh_mot(kieu, loai, rng):
    nghieng, day, run, lon_xon, co = KIEU_MOT[kieu]
    giay = to_giay(rng)
    ve(giay, dinh_hinh(loai, rng.uniform(170, 240) * co, rng.uniform(0, 6.28)) + [509, 360], DEN, day, rng, run)
    nen = np.full((H, W, 3), (75, 95, 115), np.uint8)
    for _ in range(12 if lon_xon else 0):
        x, y, w, h = int(rng.integers(0, W)), int(rng.integers(0, H)), *rng.integers(30, 260, 2)
        cv2.rectangle(nen, (x, y), (x + int(w), y + int(h)), tuple(int(v) for v in rng.integers(20, 230, 3)), -1)
    return hu_hong(chup(giay, nen, nghieng, rng, .75)[0], rng)


def do_mot(viec):
    kieu, hat, so_canh = viec
    dung = Counter()
    for m, loai in enumerate(CAN_NHAN + GAY_NHIEU):
        for j in range(so_canh):
            kq = [d["ten"] for d in nhan(canh_mot(kieu, loai, np.random.default_rng([hat, m, j])))]
            dung[loai in CAN_NHAN] += kq == ([loai] if loai in CAN_NHAN else [])
    return kieu, dung[True], 4 * so_canh, dung[False], 3 * so_canh


def main():
    ap = argparse.ArgumentParser(description="Đo trên cảnh camera giả lập")
    ap.add_argument("--code", default=str(Path(__file__).with_name("main.py")), help="tệp chương trình cần đo")
    ap.add_argument("--hat-giong", type=int, default=2026)
    ap.add_argument("--so-canh", type=int, default=20, help="số cảnh mỗi loại")
    ap.add_argument("--luu", help="thư mục lưu ảnh ví dụ")
    args = ap.parse_args()

    with ProcessPoolExecutor(3, initializer=nap, initargs=(args.code,)) as ex:
        nhieu = ex.map(do_nhieu, [(k, args.hat_giong, args.so_canh) for k in KIEU_NHIEU])
        mot = ex.map(do_mot, [(k, args.hat_giong, args.so_canh) for k in KIEU_MOT])
        print(f"Tệp: {args.code}\n\nNhiều hình trong khung    Đúng / tổng số hình    Thừa")
        cong = np.zeros(3, int)
        for kieu, *so in nhieu:
            print(f"{kieu:26}{so[0]:5}/{so[1]:<17}{so[2]:5}")
            cong += so
        print(f"{'Tổng':26}{cong[0]:5}/{cong[1]:<17}{cong[2]:5}")
        print("\nMột hình trong khung      Nhận đúng    Loại đúng hình khác")
        cong = np.zeros(4, int)
        for kieu, *so in mot:
            print(f"{kieu:26}{so[0]:5}/{so[1]:<8}{so[2]:5}/{so[3]}")
            cong += so
        print(f"{'Tổng':26}{cong[0]:5}/{cong[1]:<8}{cong[2]:5}/{cong[3]}")

    if args.luu:
        nap(args.code)
        thu_muc = Path(args.luu)
        thu_muc.mkdir(parents=True, exist_ok=True)
        for i, kieu in enumerate(KIEU_NHIEU):
            anh, _ = canh_nhieu(kieu, np.random.default_rng([args.hat_giong, 0]))
            for d in nhan(anh):
                nd.ve_mot_hinh(anh, d, d["ten"])
            cv2.imwrite(str(thu_muc / f"{i + 1}.png"), anh)


if __name__ == "__main__":
    main()
