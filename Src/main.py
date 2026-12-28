#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NHAN DIEN HINH HOC CO BAN (tron / vuong / chu nhat / tam giac) - BAN NANG CAO
Chay bang camera MacBook (macOS, AVFoundation) hoac tren anh tinh.

Cai dat : pip install opencv-python numpy
Chay    : python main.py                 # camera mac dinh
          python main.py --camera 1      # chon camera khac
          python main.py --image a.png   # nhan dien tren anh
          python main.py --selftest      # tu kiem tra do chinh xac

Phim tat: q/ESC = thoat | m = doi che do tach hinh | i = dao cuc (sang<->toi)
          d = bat/tat anh nhi phan | p = tam dung | s = chup anh
          g = bat/tat che do giay (nan thang to giay, chi nhan dien hinh tren giay)
"""
import argparse
import math
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

# ============================== CAU HINH ==============================
WINDOW = "Nhan Dang Hinh Hoc - Camera"
WINDOW_DEBUG = "Anh nhi phan (debug)"
FONT = cv2.FONT_HERSHEY_SIMPLEX

MAU = {  # BGR
    "Tam giac": (0, 165, 255),
    "Hinh vuong": (0, 200, 0),
    "Hinh chu nhat": (255, 90, 0),
    "Hinh tron": (0, 0, 255),
}

CAC_CHE_DO = ["Auto", "Otsu", "Canny"]

# --- Nguong phan loai (do do khop hinh, 0..1) ---
RECT_FILL_MIN = 0.88    # dien tich / khung chu nhat xoay nho nhat   (chu nhat/vuong ~0.9-1.0)
RECT_GOC_LECH = 20      # moi goc cua tu giac phai nam trong 90 +- do nay
TI_LE_VUONG = 1.20      # canh dai / canh ngan <= gia tri nay => hinh vuong
TRI_FILL_MIN = 0.86     # dien tich / tam giac bao nho nhat           (tam giac ~0.9-1.0)
CIRC_FILL_MIN = 0.85    # dien tich / hinh tron bao nho nhat          (tron ~0.93-1.0, hoi meo do nghieng ~0.85+)
CIRC_DO_TRON_MIN = 0.96  # 4*pi*S / chu_vi^2 (tren bao loi)          (tron ~0.97-1.0, luc giac ~0.93: chan nham)
MAX_DINH = 6            # so dinh toi da (sau khi loc) cho tu giac / tam giac
TI_LE_TG_MAX = 5.0      # tam giac qua det thuong la khe ho / bong do
TI_LE_CN_MAX = 4.0      # chu nhat qua dai (>4:1) thuong la thanh/vach giao dien, khong phai hinh ve

# --- Chong nhan nham vat the that (dien thoai, ban tay, khuon mat...) ---
DO_DAC_MIN = 0.90       # dien_tich_contour / dien_tich_bao_loi: vat that thuong lom, hinh ve thi dac
LECH_DA_GIAC_MAX = 0.06   # do lech trung vi cua bien so voi da giac ly tuong (chia sqrt(S)); hinh dung ~0.01-0.045
LECH_TRON_MAX = 0.06    # do lech ban kinh (do lech chuan / ban kinh trung binh); hinh tron dung ~0.003-0.025
DT_CHUA_MIN = 0.15      # hinh chiem > 15% khung ma chua hinh khac ben trong => la to giay/man hinh, bo

# --- Tach cac hinh chong / cham nhau thanh tung hinh rieng ---
TACH_MAT_MAX = 7        # xet toi da bay nhieu o trong trong mot cum net
TACH_LECH_MAX = 0.04    # hinh ghep tu cac o phai khop chat hon binh thuong
TACH_DAC_MIN = 0.95
TACH_BAM_NET = 0.93     # canh keo dai phai nam tren net ve that it nhat 93%
TACH_NET_MOI = 0.5      # moi hinh phai giai thich them it nhat 50% net cua chinh no

# --- On dinh theo thoi gian (chong nhap nhay) ---
VOTE_N = 9              # nho nhan cua N khung hinh gan nhat
MIN_HIT = 4             # phai thay it nhat bay nhieu khung moi hien thi
MIN_TY_LE_BAU = 0.6     # nhan thang phai chiem >= 60% so phieu
MAX_MISS = 8            # mat dau bao nhieu khung thi bo theo doi
GIU_HIEN_THI = 3        # van giu nhan them toi da N khung khi bi mat dau tam thoi

# --- Che do giay: tim to giay, nan thang phoi canh roi moi nhan dien ---
GIAY_DT_MIN = 0.10      # to giay phai chiem it nhat 10% khung hinh
GIAY_KHOP_MIN = 0.93    # dien tich bao loi / dien tich tu giac
GIAY_SANG_HON = 18      # mat giay phai sang hon vung ngay ben ngoai it nhat bay nhieu muc xam
GIAY_CANH_DAI = 900     # canh dai cua anh giay sau khi nan (pixel)
GIAY_RO_CANH = 0.6      # canh nao cung phai ro it nhat 60% chieu dai
GIAY_SO_MAX = 3         # xet toi da 3 to giay cung luc
GIAY_GIU = 8            # giu vi tri giay them N khung neu mat dau tam thoi
TIEU_CU = 0.9           # tieu cu camera uoc luong, tinh theo be rong khung hinh
# =======================================================================


def nothing(_):
    pass


# ----------------------------- HINH HOC -----------------------------
def tinh_goc(a, b, c):
    """Goc (do) tai dinh b cua tam giac a-b-c."""
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return math.degrees(math.acos(float(np.clip(cos, -1.0, 1.0))))


def lam_sach_dinh(pts, peri, ngat=0.05, goc_thang=168.0):
    """Gop dinh qua gan nhau (net ve tay bi bo goc) va bo dinh gan thang hang."""
    pts = [np.array(p, dtype=np.float64) for p in pts]
    while len(pts) > 3:
        n = len(pts)
        d = [np.linalg.norm(pts[i] - pts[(i + 1) % n]) for i in range(n)]
        i = int(np.argmin(d))
        if d[i] >= ngat * peri:
            break
        j = (i + 1) % n
        pts[i] = (pts[i] + pts[j]) / 2
        del pts[j]
    while len(pts) > 3:
        n = len(pts)
        g = [tinh_goc(pts[i - 1], pts[i], pts[(i + 1) % n]) for i in range(n)]
        i = int(np.argmax(g))
        if g[i] <= goc_thang:
            break
        del pts[i]
    return np.array(pts)


def do_lech(contour, ten, dinh, tam, A):
    """Do lech cua bien that so voi hinh ly tuong (cang nho cang chuan)."""
    pts = contour.reshape(-1, 2).astype(np.float32)
    if len(pts) > 240:
        pts = pts[:: len(pts) // 240]
    if ten == "Hinh tron":
        d = np.hypot(pts[:, 0] - tam[0], pts[:, 1] - tam[1])
        return float(d.std() / max(d.mean(), 1e-6))
    poly = dinh.reshape(-1, 1, 2).astype(np.float32)
    kc = [abs(cv2.pointPolygonTest(poly, (float(x), float(y)), True)) for x, y in pts]
    return float(np.median(kc) / math.sqrt(A))  # median: mui nhon tam giac khong lam hong ket qua


def phan_loai(contour, eps_ratio):
    """
    Phan loai mot contour. Tra ve dict hoac None.
    Dung 3 do do khop doc lap (khong phu thuoc thu tu kiem tra):
      chu nhat/vuong -> area / minAreaRect         (~0.5 voi tam giac, ~0.785 voi tron)
      tam giac       -> area / minEnclosingTriangle (~0.5 voi vuong,   ~0.6   voi tron)
      tron           -> area / minEnclosingCircle   (~0.64 voi vuong,  ~0.41  voi tam giac)
    """
    hull = cv2.convexHull(contour)  # bo cac cho lom do net ve tay
    A = cv2.contourArea(hull)
    P = cv2.arcLength(hull, True)
    if A < 1 or P < 1:
        return None

    circ = 4 * np.pi * A / (P * P)
    (_, _), r = cv2.minEnclosingCircle(hull)
    circ_fill = A / (np.pi * r * r) if r > 0 else 0.0

    (_, _), (rw, rh), _ = cv2.minAreaRect(hull)
    if min(rw, rh) < 1:
        return None
    rect_fill = A / (rw * rh)
    ti_le = max(rw, rh) / min(rw, rh)

    tri_fill = 0.0
    try:
        tri_area, _ = cv2.minEnclosingTriangle(hull)
        if tri_area > 0:
            tri_fill = A / tri_area
    except cv2.error:
        pass

    # Vat the that (dien thoai, tay...) co bien loi lom ngoai bao loi => loai ngay
    do_dac = cv2.contourArea(contour) / A
    if do_dac < DO_DAC_MIN:
        return None

    approx = cv2.approxPolyDP(hull, eps_ratio * P, True).reshape(-1, 2)
    dinh = lam_sach_dinh(approx, P)
    n = len(dinh)

    ten, khop = None, 0.0

    # 1) Chu nhat / vuong
    if rect_fill >= RECT_FILL_MIN and n <= MAX_DINH:
        ok = True
        if n == 4:
            goc = [tinh_goc(dinh[i - 1], dinh[i], dinh[(i + 1) % 4]) for i in range(4)]
            ok = all(abs(g - 90) <= RECT_GOC_LECH for g in goc)
            canh = [np.linalg.norm(dinh[i] - dinh[(i + 1) % 4]) for i in range(4)]
            a, b = (canh[0] + canh[2]) / 2, (canh[1] + canh[3]) / 2
            ti_le = max(a, b) / max(min(a, b), 1e-6)
        if ok and ti_le <= TI_LE_CN_MAX:
            ten = "Hinh vuong" if ti_le <= TI_LE_VUONG else "Hinh chu nhat"
            khop = rect_fill

    # 2) Tam giac
    if ten is None and tri_fill >= TRI_FILL_MIN and n <= MAX_DINH and ti_le <= TI_LE_TG_MAX:
        ten, khop = "Tam giac", tri_fill

    # 3) Hinh tron
    if ten is None and circ_fill >= CIRC_FILL_MIN and circ >= CIRC_DO_TRON_MIN:
        ten, khop = "Hinh tron", circ_fill

    if ten is None:
        return None

    m = cv2.moments(hull)
    tam = (m["m10"] / m["m00"], m["m01"] / m["m00"]) if m["m00"] else tuple(hull[0][0])

    # Kiem tra bien that co bam sat hinh ly tuong khong (loai vat the co hinh dang "gan giong")
    lech = do_lech(contour, ten, dinh, tam, A)
    if lech > (LECH_TRON_MAX if ten == "Hinh tron" else LECH_DA_GIAC_MAX):
        return None

    return dict(ten=ten, khop=float(min(khop, 1.0)), n=n, dinh=dinh, hull=hull, tam=tam, lech=lech,
                area=A, ti_le=ti_le, circ=circ, rect_fill=rect_fill,
                tri_fill=tri_fill, circ_fill=circ_fill)


# --------------------------- TIEN XU LY ---------------------------
def tu_dong_dao_cuc(binary):
    """Nen thuong chiem phan vien anh. Vien trang => nen trang => dao de vat the thanh trang."""
    h, w = binary.shape
    m = max(2, min(h, w) // 50)
    vien = np.concatenate([binary[:m].ravel(), binary[-m:].ravel(),
                           binary[:, :m].ravel(), binary[:, -m:].ravel()])
    return cv2.bitwise_not(binary) if vien.mean() > 127 else binary


def uoc_luong_nen(gray):
    """
    Uoc luong do sang nen (bong do, vignette) bang median o do phan giai thap.
    Vat the nho hon ~1/2 cua so median khong anh huong den nen uoc luong.
    """
    h, w = gray.shape
    nho = cv2.resize(gray, (max(w // 8, 8), max(h // 8, 8)), interpolation=cv2.INTER_AREA)
    k = int(min(nho.shape) * 0.75) | 1
    nen = cv2.medianBlur(nho, k)
    return cv2.resize(nen, (w, h), interpolation=cv2.INTER_LINEAR)


LUONG = ThreadPoolExecutor(max_workers=3)  # OpenCV nha GIL nen cac phep loc doc lap chay song song duoc


def tao_mat_na(frame, cfg):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    che_do = CAC_CHE_DO[cfg["che_do"] % len(CAC_CHE_DO)]

    if che_do == "Auto":
        # Mat na net manh (xem cuoi ham) la phep cham nhat: cho chay truoc o luong khac
        kk = max(21, int(min(gray.shape) * 0.04)) | 1
        k_ink = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk))
        viec_bh = LUONG.submit(cv2.morphologyEx, blur, cv2.MORPH_BLACKHAT, k_ink)
        viec_tp = LUONG.submit(cv2.morphologyEx, blur, cv2.MORPH_TOPHAT, k_ink)
        # Tru nen sang -> vat the sang hay toi hon nen deu duoc tach, khong lo bong do / do sang khong deu
        diff = blur.astype(np.float32) - uoc_luong_nen(blur).astype(np.float32)
        sigma = 1.4826 * float(np.median(np.abs(diff)))  # do nhieu cua nen
        t = cfg["nguong"] if cfg["nguong"] > 0 else max(25.0, 5.0 * sigma)
        mask = np.abs(diff) > t
        # Them kenh bao hoa (S): bat duoc vat mau nhat (vang, cam...) co do sang gan bang nen
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        s = cv2.GaussianBlur(hsv[:, :, 1], (7, 7), 0)
        ds = s.astype(np.float32) - uoc_luong_nen(s).astype(np.float32)
        t_s = max(40.0, 6.0 * 1.4826 * float(np.median(np.abs(ds))))
        mask |= (np.abs(ds) > t_s) & (hsv[:, :, 2] > 80)  # bo vung qua toi vi mau o do rat nhieu
        th = mask.astype(np.uint8) * 255
    elif che_do == "Otsu":
        if cfg["nguong"] == 0:
            _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, th = cv2.threshold(blur, cfg["nguong"], 255, cv2.THRESH_BINARY)
        th = tu_dong_dao_cuc(th)
    else:  # Canny: bam theo bien canh, hop hinh chi co net vien / nen it bong do
        otsu_val, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        hi = max(30.0, otsu_val)
        edges = cv2.Canny(blur, 0.5 * hi, hi)
        th = cv2.dilate(edges, k_close, iterations=2)

    if cfg["dao"]:
        th = cv2.bitwise_not(th)

    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k_close, iterations=2)  # noi net dut, lap lo nho
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, k_open, iterations=1)    # bo cham nhieu
    masks = [th]

    if che_do == "Auto":
        # Mat na thu 2: NET MANH (vong tron ve tren giay / man hinh dien thoai...).
        # Black-hat/Top-hat bat duong nho toi hay sang hon vung xung quanh, bat ke nen tong the sang hay toi.
        bh, tp = viec_bh.result(), viec_tp.result()
        t_ink = cfg["nguong"] if cfg["nguong"] > 0 else 30
        ink = ((bh > t_ink) | (tp > t_ink)).astype(np.uint8) * 255
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k3, iterations=2)  # khong OPEN de khong mat net manh
        masks.append(ink)
    return masks


def loai_trung(dets, mask):
    """
    Bo ket qua lap: cung mot hinh tim thay o hai mat na, hoac bien ngoai + bien trong cua mot net day.
    Hinh nho ve ben trong hinh lon (giua hai bien la khoang trong) van duoc giu.
    """
    giu = []
    for d in sorted(dets, key=lambda x: -x["area"]):
        trung = False
        for k in giu:
            if d["area"] < 0.35 * k["area"] or cv2.pointPolygonTest(
                    k["hull"], (float(d["tam"][0]), float(d["tam"][1])), False) < 0:
                continue
            x, y, w, h = cv2.boundingRect(np.vstack([k["hull"], d["hull"]]))
            a, b = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
            cv2.fillPoly(a, [k["hull"] - (x, y)], 255)
            cv2.fillPoly(b, [d["hull"] - (x, y)], 255)
            khac = cv2.bitwise_xor(a, b) > 0
            if khac.sum() < 0.15 * k["area"] or (mask[y:y + h, x:x + w][khac] > 0).mean() > 0.75:
                trung = True
                break
        if not trung:
            giu.append(d)
    return giu


def keo_dai_canh(hull, k):
    """Lay k canh dai nhat cua bao loi, keo dai cho cat nhau de phuc hoi cac goc bi mat."""
    p = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(np.float64)
    if len(p) < k:
        return None
    dai = [np.linalg.norm(p[(i + 1) % len(p)] - p[i]) for i in range(len(p))]
    canh = sorted(np.argsort(dai)[-k:])
    dinh = []
    for a, b in zip(canh, canh[1:] + canh[:1]):
        p1, u = p[a], p[(a + 1) % len(p)] - p[a]
        p2, v = p[b], p[(b + 1) % len(p)] - p[b]
        mau = u[0] * v[1] - u[1] * v[0]
        if abs(mau) < 0.2 * np.linalg.norm(u) * np.linalg.norm(v):
            return None
        dinh.append(p1 + u * ((p2 - p1)[0] * v[1] - (p2 - p1)[1] * v[0]) / mau)
    moi = np.array(dinh)
    if np.abs(moi).max() > 2000:
        return None
    ti = cv2.contourArea(moi.astype(np.float32)) / max(cv2.contourArea(hull), 1)
    return np.round(moi).astype(np.int32).reshape(-1, 1, 2) if 0.9 < ti < 1.35 else None


def tach_hinh(contours, i, con, cfg):
    """
    Cum net gom nhieu hinh chong / cham nhau. Cac net chia cum thanh nhieu o trong; moi hinh goc la hop
    cua mot so o ke nhau. Thu cac hop do, giu nhung hinh khop chat va giai thich duoc nhieu net nhat.
    """
    con = sorted(con, key=lambda j: -cv2.contourArea(contours[j]))
    con = [j for j in con[:TACH_MAT_MAX] if cv2.contourArea(contours[j]) >= 60]
    if not con:
        return []
    x, y, w, h = cv2.boundingRect(contours[i])
    tl = min(1.0, 360.0 / max(w, h))
    le = 12
    W, H = int(w * tl) + 2 * le, int(h * tl) + 2 * le

    def thu(c):
        return np.round((c - (x, y)) * tl).astype(np.int32) + le

    net = np.zeros((H, W), np.uint8)
    cv2.fillPoly(net, [thu(contours[i])], 255)
    o = []
    for j in con:
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [thu(contours[j])], 255)
        net[m > 0] = 0
        o.append(m)
    # Be day net: lay o giua net (khong lay cho cac net giao nhau vi o do day hon)
    kc = cv2.distanceTransform(net, cv2.DIST_L2, 3)
    dinh_net = kc[(kc >= cv2.dilate(kc, np.ones((3, 3)))) & (kc > 0.9)]
    if dinh_net.size == 0:
        return []
    r = int(math.ceil(float(np.median(dinh_net)))) + 1
    if r > 0.12 * max(W, H):
        return []  # khoi dac, khong phai net ve
    k_no = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    no = [cv2.dilate(m, k_no) for m in o]
    n = len(o)
    ke = [[a != b and int(np.count_nonzero(no[a] & no[b])) > 6 * r for b in range(n)] for a in range(n)]

    net_rong = cv2.dilate(net, k_no)

    def bam_net(c):
        """Ty le chu vi cua hinh nam tren net ve that."""
        v = np.zeros((H, W), np.uint8)
        cv2.polylines(v, [c], True, 255, 1)
        return float((net_rong[v > 0] > 0).mean()) if v.any() else 0.0

    def xet(c):
        """Phan loai mot hop; neu goc bi mat o cho net cat nhau thi thu phuc hoi roi doi chieu voi net."""
        d = phan_loai(c, cfg["eps"])
        if d is not None and d["lech"] <= TACH_LECH_MAX:
            return c, d
        if n < 2:
            return c, None  # hinh dung rieng: khong co net cat nhau nen khong duoc doan goc
        hull = cv2.convexHull(c)
        thu_lai = [keo_dai_canh(hull, 3), keo_dai_canh(hull, 4)]
        if len(c) >= 5:
            (cx, cy), truc, goc = cv2.fitEllipse(c)
            if min(truc) > 0 and max(truc) < 1.3 * min(truc):
                thu_lai.append(cv2.ellipse2Poly((int(cx), int(cy)), (int(truc[0] / 2), int(truc[1] / 2)),
                                                int(goc), 0, 360, 5).reshape(-1, 1, 2))
        for moi in thu_lai:
            if moi is None or bam_net(moi) < TACH_BAM_NET:
                continue
            d = phan_loai(moi, cfg["eps"])
            if d is not None:
                d["lech"] = TACH_LECH_MAX  # hinh phuc hoi: xep sau hinh khop truc tiep
                return moi, d
        return c, None

    ung_vien = []
    for tap in range(1, 1 << n):
        chon = [a for a in range(n) if tap >> a & 1]
        tham, cho = {chon[0]}, [chon[0]]
        while cho:
            a = cho.pop()
            for b in chon:
                if b not in tham and ke[a][b]:
                    tham.add(b)
                    cho.append(b)
        if len(tham) < len(chon):
            continue
        hop = no[chon[0]].copy()
        for a in chon[1:]:
            hop |= no[a]
        hop = cv2.erode(hop, k_no)  # no roi co lai: noi qua net ma van giu goc nhon
        cs, _ = cv2.findContours(hop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        A = cv2.contourArea(c)
        if A < cfg["min_area"] * tl * tl or A < TACH_DAC_MIN * cv2.contourArea(cv2.convexHull(c)):
            continue
        c, d = xet(c)
        if d is None:
            continue
        vien = np.zeros((H, W), np.uint8)
        cv2.drawContours(vien, [c], -1, 255, 4 * r + 1)
        # Phong tu mep trong ra giua net
        phong = 1 + r * cv2.arcLength(d["hull"], True) / (2 * d["area"])
        tam = np.array(d["tam"])
        d["hull"] = (d["hull"] - tam) * phong + tam
        d["dinh"] = (d["dinh"] - tam) * phong + tam
        d["area"] *= phong * phong
        ung_vien.append((d, (vien > 0) & (net > 0)))

    kq, con_lai = [], net > 0
    tong_net = max(np.count_nonzero(con_lai), 1)
    while ung_vien:
        diem = [np.count_nonzero(v & con_lai) * (1 - 8 * d["lech"]) for d, v in ung_vien]
        d, v = ung_vien.pop(int(np.argmax(diem)))
        if np.count_nonzero(v & con_lai) < TACH_NET_MOI * np.count_nonzero(v):
            continue
        con_lai &= ~v
        goc = np.array([x, y], np.float64)
        d["hull"] = np.round((d["hull"] - le) / tl + goc).astype(np.int32)
        d["dinh"] = (d["dinh"] - le) / tl + goc
        d["tam"] = tuple((np.array(d["tam"]) - le) / tl + goc)
        d["area"] /= tl * tl
        d["bbox"] = cv2.boundingRect(d["hull"])
        kq.append(d)
    for d in kq:  # de so sanh khi hai mat na cung tach mot cum
        d["cum"] = ((x, y, w, h), 1 - np.count_nonzero(con_lai) / tong_net)
    return kq


def chon_cum(cu, moi):
    """Hai mat na tach cung mot cum theo hai cach: chi giu cach giai thich duoc nhieu net hon."""
    def de(a, b):
        (x1, y1, w1, h1), (x2, y2, w2, h2) = a["cum"][0], b["cum"][0]
        giao = max(0, min(x1 + w1, x2 + w2) - max(x1, x2)) * max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
        return giao > 0.5 * min(w1 * h1, w2 * h2)

    def thua(d, ben_kia, uu_tien):
        return "cum" in d and any("cum" in k and de(d, k) and (
            k["cum"][1] > d["cum"][1] + 0.02 or (uu_tien and k["cum"][1] >= d["cum"][1] - 0.02)) for k in ben_kia)

    return [d for d in cu if not thua(d, moi, False)] + [d for d in moi if not thua(d, cu, True)]


def tim_hinh_trong_mat_na(mask, frame_shape, cfg):
    h_img, w_img = frame_shape[:2]
    contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    hier = hier[0]
    max_area = cfg["max_area_ratio"] * w_img * h_img
    bien = 3  # bo hinh cham mep khung hinh (bi cat mot phan -> de nhan sai)
    dt = [cv2.contourArea(c) for c in contours]
    cac_con = {}
    for i, hh in enumerate(hier):
        if hh[3] != -1:
            cac_con.setdefault(hh[3], []).append(i)

    dets = []
    for i, c in enumerate(contours):
        parent = hier[i][3]
        # Lo ben trong mot khoi qua lon (vd to giay tren ban toi) van duoc xet
        if parent != -1 and dt[parent] <= max_area:
            continue
        if dt[i] < cfg["min_area"] or dt[i] > max_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if x <= bien or y <= bien or x + w >= w_img - bien or y + h >= h_img - bien:
            continue
        d = phan_loai(c, cfg["eps"])
        o_lon = [j for j in cac_con.get(i, []) if dt[j] >= 0.02 * dt[i]]
        tach = tach_hinh(contours, i, o_lon, cfg) if len(o_lon) >= (1 if d is None and cfg.get("tren_giay") else 2) else []
        if tach:
            dets += tach
        elif d is not None:
            d["bbox"] = (x, y, w, h)
            dets.append(d)
    return dets


def bo_vat_chua(dets, frame, cfg):
    """
    To giay / man hinh lon ma ben trong co hinh khac => day la nen, khong phai hinh can nhan.
    Hinh lon chi ve bang net (ben trong va ben ngoai cung mau) thi van giu.
    """
    h_img, w_img = frame.shape[:2]
    gioi_han = DT_CHUA_MIN * w_img * h_img
    giu = []
    for d in dets:
        co_hinh_trong = d["area"] > gioi_han and any(
            k is not d and k["area"] <= 0.35 * d["area"] and cv2.pointPolygonTest(
                d["hull"], (float(k["tam"][0]), float(k["tam"][1])), False) >= 0 for k in dets)
        if co_hinh_trong:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if abs(chenh_sang(gray, d["hull"].reshape(-1, 2).astype(np.float32))) >= GIAY_SANG_HON:
                continue
        giu.append(d)
    return giu


def phat_hien(frame, cfg):
    """Tra ve (danh sach hinh da nhan dien, anh nhi phan de debug)."""
    masks = tao_mat_na(frame, cfg)
    debug = masks[0]
    for mk in masks[1:]:
        debug = cv2.bitwise_or(debug, mk)
    dets = []
    for mk in masks:
        dets = chon_cum(dets, tim_hinh_trong_mat_na(mk, frame.shape, cfg))
    dets = loai_trung(dets, debug)
    if not cfg.get("tren_giay"):
        dets = bo_vat_chua(dets, frame, cfg)
    return dets, debug


# ----------------------------- CHE DO GIAY -----------------------------
def sap_xep_goc(pts):
    """Sap 4 goc theo chieu kim dong ho, bat dau tu goc tren-trai."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def chenh_sang(gray, goc):
    """Do sang trung vi ben trong tru vung ngay ben ngoai mot da giac loi."""
    c = goc.mean(axis=0)
    trong, ngoai, sat = (np.zeros(gray.shape, np.uint8) for _ in range(3))
    for m, k in ((trong, 0.93), (sat, 1.04), (ngoai, 1.16)):
        cv2.fillConvexPoly(m, np.round(c + (goc - c) * k).astype(np.int32), 255)
    vung_trong = gray[trong > 0]
    vung_ngoai = gray[(ngoai > 0) & (sat == 0)]
    if vung_trong.size == 0 or vung_ngoai.size == 0:
        return 0.0
    return float(np.median(vung_trong)) - float(np.median(vung_ngoai))


def ro_canh(gray, goc):
    """
    Moi canh cua giay phai co ben trong sang hon ngay ben ngoai. Tra ve ty le diem dat cua canh kem nhat
    (ngon tay che mot doan van chap nhan duoc, goc tim lech thi khong).
    """
    kem = 1.0
    tam = goc.mean(axis=0)
    for a, b in zip(goc, np.roll(goc, -1, axis=0)):
        u = (b - a) / (np.linalg.norm(b - a) + 1e-6)
        ph = np.array([-u[1], u[0]])
        if np.dot(tam - a, ph) < 0:
            ph = -ph
        diem = a + np.linspace(0.05, 0.95, 40)[:, None] * (b - a)

        def do_sang(lech):
            q = np.round(diem + ph * lech).astype(int)
            return gray[np.clip(q[:, 1], 0, gray.shape[0] - 1),
                        np.clip(q[:, 0], 0, gray.shape[1] - 1)].astype(np.float32)

        kem = min(kem, float((do_sang(5) - do_sang(-5) > 8).mean()))
    return kem


def tim_cac_giay(frame):
    """Tra ve danh sach to giay, moi to la 4 goc (toa do anh goc), to lon truoc."""
    h, w = frame.shape[:2]
    tl = 640.0 / max(h, w)
    nho = cv2.resize(frame, None, fx=tl, fy=tl, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(nho, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    k = np.ones((3, 3), np.uint8)
    s = cv2.cvtColor(nho, cv2.COLOR_BGR2HSV)[:, :, 1]
    otsu, sang = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Nguong cao hon: tach giay khoi vat sang vua nam sat ben canh
    rat_sang = [((gray > otsu + p * (float(np.percentile(gray, 97)) - otsu)) & (s < 70)).astype(np.uint8) * 255
                for p in (0.4, 0.65)]
    canh = cv2.dilate(cv2.Canny(gray, 25, 75), k, iterations=1)
    trang = ((gray > 90) & (s < 70)).astype(np.uint8) * 255  # giay: sang va it mau
    ung_vien = []
    for mask in (sang, trang, cv2.bitwise_and(trang, cv2.bitwise_not(canh)), canh, *rat_sang):
        cs, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            hull = cv2.convexHull(c)
            A = cv2.contourArea(hull)
            if A < GIAY_DT_MIN * gray.size:
                continue
            tu_giac = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
            if len(tu_giac) != 4:
                continue
            goc = sap_xep_goc(tu_giac)
            if goc.min() <= 2 or goc[:, 0].max() >= nho.shape[1] - 3 or goc[:, 1].max() >= nho.shape[0] - 3:
                continue  # giay bi cat mep: khong nan dung duoc
            A4 = cv2.contourArea(goc)
            if min(A, A4) / max(A, A4) >= GIAY_KHOP_MIN:
                ro = ro_canh(gray, goc)
                if ro >= GIAY_RO_CANH:
                    ung_vien.append((A4 * ro * ro, goc))
    ds = []
    for _, goc in sorted(ung_vien, key=lambda x: -x[0]):
        tam = tuple(float(v) for v in goc.mean(axis=0))
        if any(cv2.pointPolygonTest(g, tam, False) >= 0 for g in ds):
            continue
        # Phai sang hon ben ngoai, de khong nham voi hinh chu nhat VE tren giay
        if chenh_sang(gray, goc) >= GIAY_SANG_HON:
            ds.append(goc)
    return [g / tl for g in ds[:GIAY_SO_MAX]]


def tim_giay(frame):
    """To giay lon nhat hoac None."""
    ds = tim_cac_giay(frame)
    return ds[0] if ds else None


def ti_le_giay(goc, w, h):
    """
    Ti le ngang/doc that cua to giay, suy ra tu phoi canh (coi tam anh la tam ong kinh).
    Gan ti le A4 thi lay dung A4.
    """
    f = TIEU_CU * max(w, h)
    m = [np.array([(x - w / 2) / f, (y - h / 2) / f, 1.0]) for x, y in goc]  # TL, TR, BR, BL
    tl, tr, br, bl = m
    k_tr = np.dot(np.cross(tl, br), bl) / np.dot(np.cross(tr, br), bl)
    k_bl = np.dot(np.cross(tl, br), tr) / np.dot(np.cross(bl, br), tr)
    ti_le = float(np.linalg.norm(k_tr * tr - tl) / np.linalg.norm(k_bl * bl - tl))
    for chuan in (math.sqrt(2), 1 / math.sqrt(2)):
        if abs(ti_le / chuan - 1) < 0.10:
            return chuan
    return min(max(ti_le, 0.3), 3.3)


def phat_hien_tren_giay(frame, goc, cfg):
    """Nan thang to giay, nhan dien ben trong, roi doi toa do ket qua ve khung hinh goc."""
    h_img, w_img = frame.shape[:2]
    ti_le = ti_le_giay(goc, w_img, h_img)
    w = int(GIAY_CANH_DAI * min(1.0, ti_le))
    h = int(GIAY_CANH_DAI * min(1.0, 1 / ti_le))
    lui, le = 7, 24  # cat mep giay that mong, roi noi them le trang de hinh sat mep khong bi bo
    dich = np.float32([[-lui, -lui], [w + lui, -lui], [w + lui, h + lui], [-lui, h + lui]])
    giay = cv2.warpPerspective(frame, cv2.getPerspectiveTransform(np.float32(goc), dich), (w, h))
    nen = tuple(float(v) for v in np.median(giay[::8, ::8].reshape(-1, 3), axis=0))
    vien = cv2.copyMakeBorder(cv2.blur(giay, (15, 15)), le, le, le, le, cv2.BORDER_REPLICATE)
    toi = np.abs(vien.astype(np.int16) - np.array(nen, np.int16)).max(axis=2) > 40
    vien[toi] = nen  # net ve cham mep khong bi keo dai ra le
    vien[le:-le, le:-le] = giay
    M = cv2.getPerspectiveTransform(np.float32(goc), dich + le)
    dets, mask = phat_hien(vien, dict(cfg, max_area_ratio=0.8, min_area=0.5 * cfg["min_area"], tren_giay=True))
    nguoc = np.linalg.inv(M)

    def ve_goc(pts):
        return cv2.perspectiveTransform(np.asarray(pts, np.float32).reshape(-1, 1, 2), nguoc)

    for d in dets:
        d["hull"] = np.round(ve_goc(d["hull"])).astype(np.int32)
        d["dinh"] = ve_goc(d["dinh"]).reshape(-1, 2)
        d["tam"] = tuple(float(v) for v in ve_goc([d["tam"]]).ravel())
        d["bbox"] = cv2.boundingRect(d["hull"])
        d["area"] = cv2.contourArea(d["hull"])
    return dets, mask


def nhan_khung(frame, cac_giay, cfg):
    """Nhan dien mot khung hinh: tren tung to giay neu co, khong thi tren toan khung."""
    if not cac_giay:
        return phat_hien(frame, cfg)
    dets, masks = [], []
    for goc in cac_giay:
        d, m = phat_hien_tren_giay(frame, goc, cfg)
        dets += d
        masks.append(m)
    return dets, masks[0]


class BoTimGiay:
    """Lam muot vi tri cac to giay giua cac khung hinh va giu lai khi mat dau thoang qua."""

    def __init__(self):
        self.ds = []  # moi phan tu: [goc, so khung mat dau]

    def cap_nhat(self, frame):
        nguong = 0.03 * max(frame.shape[:2])
        moi = tim_cac_giay(frame)
        con = []
        for goc, miss in self.ds:
            tam = goc.mean(axis=0)
            j = next((j for j, g in enumerate(moi)
                      if cv2.pointPolygonTest(g, (float(tam[0]), float(tam[1])), False) >= 0), None)
            if j is not None:
                g = moi.pop(j)
                con.append([g if np.abs(g - goc).max() > nguong else 0.6 * goc + 0.4 * g, 0])
            elif miss < GIAY_GIU and not any(cv2.pointPolygonTest(
                    np.float32(goc), tuple(float(v) for v in g.mean(axis=0)), False) >= 0 for g in moi):
                con.append([goc, miss + 1])
        self.ds = (con + [[g, 0] for g in moi])[:GIAY_SO_MAX]
        return [np.float32(g) for g, _ in self.ds]


# --------------------------- THEO DOI + BO PHIEU ---------------------------
class Vet:
    _next = 1

    def __init__(self, det):
        self.id = Vet._next
        Vet._next += 1
        self.nhan = deque(maxlen=VOTE_N)
        self.hit = 0
        self.miss = 0
        self.cap_nhat(det)

    def cap_nhat(self, det):
        self.det = det
        self.tam = det["tam"]
        self.nhan.append(det["ten"])
        self.hit += 1
        self.miss = 0

    @property
    def ten(self):
        ten, dem = Counter(self.nhan).most_common(1)[0]
        return ten, dem / len(self.nhan)

    @property
    def xac_nhan(self):
        return self.hit >= MIN_HIT and self.ten[1] >= MIN_TY_LE_BAU


class BoTheoDoi:
    def __init__(self):
        self.vets = []

    def cap_nhat(self, dets):
        cap = []
        for i, v in enumerate(self.vets):
            for j, d in enumerate(dets):
                dist = math.hypot(v.tam[0] - d["tam"][0], v.tam[1] - d["tam"][1])
                co, co_cu = math.sqrt(d["area"]), math.sqrt(v.det["area"])
                # So ca kich thuoc: hai hinh long nhau co tam trung nhau
                if dist < max(40.0, 0.6 * co) and 0.7 < co / co_cu < 1.43:
                    cap.append((dist + abs(co - co_cu), i, j))
        cap.sort()
        dung_v, dung_d = set(), set()
        for _, i, j in cap:
            if i in dung_v or j in dung_d:
                continue
            self.vets[i].cap_nhat(dets[j])
            dung_v.add(i)
            dung_d.add(j)
        for i, v in enumerate(self.vets):
            if i not in dung_v:
                v.miss += 1
        for j, d in enumerate(dets):
            if j not in dung_d:
                self.vets.append(Vet(d))
        self.vets = [v for v in self.vets if v.miss <= MAX_MISS]
        # Chi tra ve cac hinh da on dinh (giu them vai khung neu bi mat dau tam thoi)
        return [v for v in self.vets if v.miss <= GIU_HIEN_THI and v.xac_nhan]


# ------------------------------- VE -------------------------------
def ve_mot_hinh(frame, det, ten, hien_dinh=True):
    mau = MAU[ten]
    x, y, w, h = det["bbox"]
    cv2.drawContours(frame, [det["hull"]], -1, mau, 3)
    cv2.rectangle(frame, (x, y), (x + w, y + h), mau, 1)
    if hien_dinh and ten != "Hinh tron":
        for p in det["dinh"]:
            cv2.circle(frame, (int(p[0]), int(p[1])), 5, (255, 255, 255), -1)
            cv2.circle(frame, (int(p[0]), int(p[1])), 5, mau, 2)

    nhan = f"{ten} {det['khop'] * 100:.0f}%"
    co = min(0.7, max(0.45, w / 220))  # hinh nho thi chu nho, do che hinh ben canh
    day = 2 if co > 0.55 else 1
    (tw, th), _ = cv2.getTextSize(nhan, FONT, co, day)
    y_nhan = max(y - 8, th + 8)
    cv2.rectangle(frame, (x, y_nhan - th - 6), (x + tw + 6, y_nhan + 4), mau, -1)
    cv2.putText(frame, nhan, (x + 3, y_nhan - 2), FONT, co, (255, 255, 255), day)
    if ten == "Hinh tron":
        thong_so = f"do tron={det['circ']:.2f}"
    else:
        thong_so = f"dinh={det['n']} ti le={det['ti_le']:.2f}"
    cv2.putText(frame, thong_so, (x, y + h + 18), FONT, 0.5, (0, 255, 255), 1)


def ve_bang(frame, thong_ke, fps, che_do, cfg, giay=""):
    lop = frame.copy()
    cv2.rectangle(lop, (0, 0), (300, 172), (0, 0, 0), -1)
    cv2.addWeighted(lop, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame, "THONG KE", (10, 25), FONT, 0.6, (255, 255, 255), 2)
    for i, (ten, so) in enumerate(thong_ke.items()):
        cv2.putText(frame, f"{ten}: {so}", (10, 52 + i * 22), FONT, 0.55, MAU[ten], 2)
    dao = " | DAO" if cfg["dao"] else ""
    cv2.putText(frame, f"Che do: {che_do}{dao}{giay}", (10, 150), FONT, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"FPS: {fps:.0f}", (10, 166), FONT, 0.5, (200, 200, 200), 1)
    h_img = frame.shape[0]
    cv2.putText(frame, "q: thoat | m: che do | g: giay | i: dao cuc | d: debug | p: dung | s: chup",
                (10, h_img - 12), FONT, 0.55, (255, 255, 255), 1)


# ------------------------------ CAMERA ------------------------------
def mo_camera(chi_so, rong, cao):
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(chi_so, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(chi_so)
    if not cap.isOpened():
        print("Loi: khong mo duoc camera.")
        if sys.platform == "darwin":
            print("- Vao System Settings > Privacy & Security > Camera, cho phep Terminal/VS Code/PyCharm.")
            print("- Neu co iPhone o gan (Continuity Camera), thu: --camera 1")
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, rong)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cao)
    frame = None
    for _ in range(20):  # bo vai khung dau de camera tu can sang/lay net
        ok, frame = cap.read()
    if frame is None or float(frame.mean()) < 2:
        print("Canh bao: khung hinh den. Kiem tra quyen Camera hoac thu --camera 1.")
    return cap


def tao_cfg(args=None):
    return dict(che_do=0, nguong=0, eps=0.025, min_area=1500, max_area_ratio=0.45, dao=False)


def chay_camera(args):
    cap = mo_camera(args.camera, args.width, args.height)
    if cap is None:
        return
    cv2.namedWindow(WINDOW)
    cv2.createTrackbar("Nguong (0=Auto)", WINDOW, 0, 255, nothing)
    cv2.createTrackbar("Epsilon x1000", WINDOW, 25, 80, nothing)
    cv2.createTrackbar("Dien tich min", WINDOW, 1500, 20000, nothing)

    cfg = tao_cfg()
    theo_doi, tim = BoTheoDoi(), BoTimGiay()
    dung_giay, cac_giay = not args.no_giay, []
    hien_debug, tam_dung = True, False
    dem_anh, fps, t_truoc = 0, 0.0, time.time()
    frame, mask, ket_qua = None, None, []
    print("Phim tat: q thoat | m che do | g giay | i dao cuc | d debug | p tam dung | s chup anh")

    while True:
        if not tam_dung:
            ok, raw = cap.read()
            if not ok:
                break
            frame = raw if args.no_flip else cv2.flip(raw, 1)
            cfg["nguong"] = cv2.getTrackbarPos("Nguong (0=Auto)", WINDOW)
            cfg["eps"] = max(cv2.getTrackbarPos("Epsilon x1000", WINDOW), 5) / 1000.0
            cfg["min_area"] = cv2.getTrackbarPos("Dien tich min", WINDOW)
            so_giay = len(cac_giay)
            cac_giay = tim.cap_nhat(frame) if dung_giay else []
            if bool(cac_giay) != bool(so_giay):
                theo_doi = BoTheoDoi()  # vua thay / vua mat giay: khong tron ket qua cu
            dets, mask = nhan_khung(frame, cac_giay, cfg)
            ket_qua = theo_doi.cap_nhat(dets)

        hien = frame.copy()
        thong_ke = {k: 0 for k in MAU}
        for v in ket_qua:
            ten, _ = v.ten
            thong_ke[ten] += 1
            ve_mot_hinh(hien, v.det, ten)
        for goc in cac_giay:
            cv2.polylines(hien, [np.round(goc).astype(np.int32)], True, (255, 255, 0), 2, cv2.LINE_AA)
        giay = "" if not dung_giay else (f" | GIAY x{len(cac_giay)}" if cac_giay else " | chua thay giay")

        t_nay = time.time()
        fps = 0.9 * fps + 0.1 / max(t_nay - t_truoc, 1e-6)
        t_truoc = t_nay
        ve_bang(hien, thong_ke, fps, CAC_CHE_DO[cfg["che_do"]], cfg, giay)

        cv2.imshow(WINDOW, hien)
        if hien_debug:
            cv2.imshow(WINDOW_DEBUG, mask)

        phim = cv2.waitKey(1) & 0xFF
        if phim in (ord("q"), 27):
            break
        elif phim == ord("m"):
            cfg["che_do"] = (cfg["che_do"] + 1) % len(CAC_CHE_DO)
            theo_doi = BoTheoDoi()
        elif phim == ord("g"):
            dung_giay, cac_giay = not dung_giay, []
            theo_doi, tim = BoTheoDoi(), BoTimGiay()
        elif phim == ord("i"):
            cfg["dao"] = not cfg["dao"]
            theo_doi = BoTheoDoi()
        elif phim == ord("d"):
            hien_debug = not hien_debug
            if not hien_debug:
                cv2.destroyWindow(WINDOW_DEBUG)
        elif phim == ord("p"):
            tam_dung = not tam_dung
        elif phim == ord("s"):
            dem_anh += 1
            ten_file = f"ket_qua_{dem_anh}.png"
            cv2.imwrite(ten_file, hien)
            print("Da luu:", ten_file)

    cap.release()
    cv2.destroyAllWindows()


# --------------------------- ANH TINH / SELFTEST ---------------------------
def chay_anh(duong_dan):
    frame = cv2.imread(duong_dan)
    if frame is None:
        print("Khong doc duoc anh:", duong_dan)
        return
    cfg = tao_cfg()
    dets, mask = phat_hien(frame, cfg)
    hien = frame.copy()
    for d in dets:
        ve_mot_hinh(hien, d, d["ten"])
        print(f"{d['ten']:14s} khop={d['khop']:.2f} dinh={d['n']} ti_le={d['ti_le']:.2f}")
    if not dets:
        print("Khong nhan dien duoc hinh nao (thu doi che do / dao cuc).")
    cv2.imwrite("ket_qua_anh.png", hien)
    print("Da luu ket_qua_anh.png")
    cv2.imshow("Ket qua", hien)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def _ve_net(img, pts, rng, jit, day, mau):
    """Ve da giac voi net 'run tay': chia nho moi canh va lech ngau nhien."""
    pts = np.asarray(pts, np.float64)
    ds = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        for t in np.linspace(0, 1, 10, endpoint=False):
            ds.append(a + (b - a) * t + rng.normal(0, jit * 0.35, 2))
    ds = np.round(np.array(ds)).astype(np.int32)
    mau = tuple(mau) if isinstance(mau, (tuple, list)) else (mau, mau, mau)
    if day == 0:
        cv2.fillPoly(img, [ds], mau, cv2.LINE_AA)
    else:
        cv2.polylines(img, [ds], True, mau, day, cv2.LINE_AA)


def _hinh_gia(loai, rng, nen_toi=False):
    H, W = 480, 640
    nen = int(rng.integers(205, 250))
    mau = int(rng.integers(0, 60))
    if nen_toi:
        nen, mau = int(rng.integers(10, 50)), int(rng.integers(200, 250))
    img = np.full((H, W, 3), nen, np.uint8)
    cx, cy = rng.integers(230, 410), rng.integers(190, 290)
    R = float(rng.integers(55, 110))
    rot = rng.uniform(0, 2 * np.pi)
    jit = rng.uniform(0.0, 0.03) * R
    day = int(rng.choice([0, 3, 4, 5, 6]))  # 0 = to dac

    def poly(goc_list, ban_kinh):
        return [(cx + r * math.cos(rot + g), cy + r * math.sin(rot + g))
                for g, r in zip(goc_list, ban_kinh)]

    if loai in ("Hinh tron", "Elip"):
        ti = rng.uniform(0.93, 1.0) if loai == "Hinh tron" else rng.uniform(0.5, 0.72)
        goc = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        pts = [(cx + R * math.cos(g + rot) * 1.0, cy + R * ti * math.sin(g + rot)) for g in goc]
        pts = [(cx + (x - cx) * math.cos(rot) - (y - cy) * math.sin(rot),
                cy + (x - cx) * math.sin(rot) + (y - cy) * math.cos(rot)) for x, y in pts]
        _ve_net(img, pts, rng, jit * 0.6, day, mau)
    elif loai == "Hinh vuong":
        k = rng.uniform(0.93, 1.07)
        r = R * 1.2
        pts = poly([np.pi / 4 + i * np.pi / 2 for i in range(4)], [r, r * k, r, r * k])
        _ve_net(img, pts, rng, jit, day, mau)
    elif loai == "Hinh chu nhat":
        w, h = R * rng.uniform(1.0, 1.5), R * rng.uniform(0.35, 0.65)
        g = math.atan2(h, w)
        d = math.hypot(w, h)
        pts = poly([g, np.pi - g, np.pi + g, -g], [d] * 4)
        _ve_net(img, pts, rng, jit, day, mau)
    elif loai == "Tam giac":
        while True:
            g = np.sort(rng.uniform(0, 2 * np.pi, 3))
            gaps = np.diff(np.append(g, g[0] + 2 * np.pi))
            if gaps.min() > np.radians(40) and gaps.max() < np.radians(200):
                break
        pts = poly(list(g), [R * 1.15] * 3)
        _ve_net(img, pts, rng, jit, day, mau)
    elif loai == "Ngu giac":
        pts = poly([i * 2 * np.pi / 5 for i in range(5)], [R * 1.1] * 5)
        _ve_net(img, pts, rng, jit, day, mau)
    elif loai == "Luc giac":
        pts = poly([i * 2 * np.pi / 6 for i in range(6)], [R * 1.1] * 6)
        _ve_net(img, pts, rng, jit, day, mau)
    elif loai == "Hinh thoi":
        pts = poly([0, np.pi / 2, np.pi, 3 * np.pi / 2], [R * 1.25, R * 0.7, R * 1.25, R * 0.7])
        _ve_net(img, pts, rng, jit, day, mau)
    elif loai == "Ngoi sao":
        pts = poly([i * np.pi / 5 for i in range(10)], [R * 1.2 if i % 2 == 0 else R * 0.5 for i in range(10)])
        _ve_net(img, pts, rng, jit, day, mau)

    # Hu hong kieu camera that: bong do, nhieu, mo
    gx = np.linspace(rng.uniform(0.65, 1.0), rng.uniform(0.85, 1.0), W)[None, :, None]
    img = np.clip(img.astype(np.float32) * gx + rng.normal(0, rng.uniform(2, 7), img.shape), 0, 255)
    return cv2.GaussianBlur(img.astype(np.uint8), (3, 3), 0)


def chay_selftest(so_lan=40):
    rng = np.random.default_rng(2024)
    can_nhan = ["Hinh tron", "Hinh vuong", "Hinh chu nhat", "Tam giac"]
    phai_bo = ["Elip", "Ngu giac", "Luc giac", "Hinh thoi", "Ngoi sao"]
    cfg = tao_cfg()
    for ci, che_do in enumerate(CAC_CHE_DO):
        cfg["che_do"] = ci
        print(f"\n===== Che do {che_do} ({so_lan} anh moi loai, nen sang + nen toi) =====")
        tong_dung = tong = 0
        for loai in can_nhan + phai_bo:
            dung, nham, sot, thua = 0, Counter(), 0, 0
            for t in range(so_lan):
                dets, _ = phat_hien(_hinh_gia(loai, rng, nen_toi=(t % 4 == 3)), cfg)
                if loai in can_nhan:
                    if not dets:
                        sot += 1
                    elif dets[0]["ten"] == loai:
                        dung += 1
                        thua += len(dets) - 1
                    else:
                        nham[dets[0]["ten"]] += 1
                else:
                    if not dets:
                        dung += 1
                    else:
                        nham[dets[0]["ten"]] += 1
            tong_dung += dung
            tong += so_lan
            ghi = f"nham thanh {dict(nham)}" if nham else ""
            print(f"  {loai:14s} {'(phai nhan)' if loai in can_nhan else '(phai bo)  '} "
                  f"dung {dung:3d}/{so_lan}  bo sot {sot:2d}  thua {thua:2d}  {ghi}")
        print(f"  => Tong: {tong_dung}/{tong} = {100 * tong_dung / tong:.1f}%")


def main():
    ap = argparse.ArgumentParser(description="Nhan dien hinh hoc co ban bang camera/anh")
    ap.add_argument("--camera", type=int, default=0, help="chi so camera (mac dinh 0)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--no-flip", action="store_true", help="khong lat guong khung hinh")
    ap.add_argument("--no-giay", action="store_true", help="tat che do giay luc khoi dong")
    ap.add_argument("--image", help="nhan dien tren 1 anh thay vi camera")
    ap.add_argument("--selftest", action="store_true", help="kiem tra tren anh gia lap")
    args = ap.parse_args()
    if args.selftest:
        chay_selftest()
    elif args.image:
        chay_anh(args.image)
    else:
        chay_camera(args)


if __name__ == "__main__":
    main()
