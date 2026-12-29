# -*- coding: utf-8 -*-
"""Kiểm thử nhanh. Chạy: python -m unittest discover -s tests -v"""
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import danh_gia
import main as nd
import tao_anh_mau as mau


def nhan(anh, che_do=0):
    cfg = nd.tao_cfg()
    cfg["che_do"] = che_do
    return Counter(d["ten"] for d in nd.phat_hien(anh, cfg)[0])


class PhanLoai(unittest.TestCase):
    MOI_LOAI_MOT = Counter({ten: 1 for ten in nd.MAU})

    def setUp(self):
        self.anh = mau.bon_hinh(mau.giay(), [(30, 30, 30)] * 4, 5)

    def test_bon_hinh_ca_ba_che_do(self):
        for i, ten in enumerate(nd.CAC_CHE_DO):
            with self.subTest(ten):
                self.assertEqual(nhan(self.anh, i), self.MOI_LOAI_MOT)

    def test_auto_chiu_duoc_bong_do(self):
        self.assertEqual(nhan(mau.bong_do(self.anh)), self.MOI_LOAI_MOT)

    def test_bo_hinh_ngoai_pham_vi(self):
        for i, ten in enumerate(nd.CAC_CHE_DO):
            with self.subTest(ten):
                self.assertEqual(nhan(mau.hinh_gay_nhieu(mau.giay()), i), Counter())

    def test_anh_trong(self):
        self.assertEqual(nhan(mau.giay()), Counter())

    def test_bo_hinh_cham_mep(self):
        anh = mau.giay()
        cv2.rectangle(anh, (0, 200), (200, 400), (30, 30, 30), -1)
        self.assertEqual(nhan(anh), Counter())

    def test_ranh_gioi_vuong_va_chu_nhat(self):
        for ti_le, ten in ((1.10, "Hinh vuong"), (1.35, "Hinh chu nhat")):
            anh = mau.giay()
            cv2.rectangle(anh, (300, 250), (300 + int(200 * ti_le), 450), (30, 30, 30), -1)
            with self.subTest(ti_le):
                self.assertEqual(nhan(anh), Counter({ten: 1}))

    def test_hinh_vuong_xoay(self):
        for goc in (15, 45, 70):
            anh = mau.giay()
            hop = cv2.boxPoints(((480, 360), (220, 220), goc))
            mau.da_giac(anh, hop, (30, 30, 30), 5)
            with self.subTest(goc):
                self.assertEqual(nhan(anh), Counter({"Hinh vuong": 1}))


class CheDoGiay(unittest.TestCase):
    """Tờ A4 đặt nghiêng trên bàn tối, quay bằng camera 1280x720."""
    GOC = np.float32([[430, 190], [850, 190], [980, 600], [300, 600]])

    def canh(self, ve, ngon_tay=False):
        giay = np.full((900, 636, 3), 235, np.uint8)
        ve(giay)
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [636, 0], [636, 900], [0, 900]]), self.GOC)
        anh = np.full((720, 1280, 3), (60, 80, 110), np.uint8)
        cv2.warpPerspective(giay, M, (1280, 720), dst=anh, borderMode=cv2.BORDER_TRANSPARENT)
        cv2.rectangle(anh, (40, 100), (220, 330), (200, 60, 30), -1)  # vật khác trên bàn
        if ngon_tay:
            cv2.ellipse(anh, (320, 500), (45, 16), 0, 0, 360, (120, 150, 200), -1)
        return anh

    def kiem_tra(self, ve, mong_doi, **kw):
        anh = self.canh(ve, **kw)
        goc = nd.tim_giay(anh)
        self.assertIsNotNone(goc, "không tìm thấy giấy")
        self.assertLess(np.abs(goc - self.GOC).max(), 12)
        dets, _ = nd.phat_hien_tren_giay(anh, goc, nd.tao_cfg())
        self.assertEqual(Counter(d["ten"] for d in dets), Counter(mong_doi))
        return dets

    def test_hinh_tron_tren_giay_nghieng(self):
        d, = self.kiem_tra(lambda g: cv2.circle(g, (318, 450), 170, (40, 40, 40), 8), {"Hinh tron": 1})
        x, y = d["tam"]
        self.assertTrue(560 < x < 720 and 330 < y < 460, d["tam"])  # tọa độ đã đổi về khung gốc

    def test_giay_khong_bi_nhan_la_hinh(self):
        self.kiem_tra(lambda g: None, {})

    def test_ngon_tay_che_mep_giay(self):
        self.kiem_tra(lambda g: cv2.circle(g, (400, 400), 130, (40, 40, 40), 8), {"Hinh tron": 1}, ngon_tay=True)

    def test_khung_ve_tren_giay_khong_phai_to_giay(self):
        for day in (6, 14):
            anh = mau.giay()
            cv2.rectangle(anh, (120, 110), (820, 600), (30, 30, 30), day)
            with self.subTest(day):
                self.assertIsNone(nd.tim_giay(anh))

    def test_giu_vi_tri_khi_mat_dau_thoang_qua(self):
        tim = nd.BoTimGiay()
        tim.cap_nhat(self.canh(lambda g: None))
        trong = np.zeros((720, 1280, 3), np.uint8)
        con = [bool(tim.cap_nhat(trong)) for _ in range(nd.GIAY_GIU + 1)]
        self.assertEqual(con, [True] * nd.GIAY_GIU + [False])


class TheoDoi(unittest.TestCase):
    @staticmethod
    def det(ten="Hinh tron", x=100.0):
        return dict(ten=ten, tam=(x, 100.0), area=5000.0)

    def test_chi_hien_sau_du_so_khung(self):
        bo = nd.BoTheoDoi()
        so = [len(bo.cap_nhat([self.det()])) for _ in range(nd.MIN_HIT)]
        self.assertEqual(so, [0] * (nd.MIN_HIT - 1) + [1])

    def test_bo_phieu_bo_qua_nhan_nham_le_te(self):
        bo = nd.BoTheoDoi()
        for ten in ["Hinh vuong"] * 6 + ["Hinh chu nhat"] * 2:
            vets = bo.cap_nhat([self.det(ten)])
        self.assertEqual(vets[0].ten[0], "Hinh vuong")

    def test_an_khi_mat_dau_lau(self):
        bo = nd.BoTheoDoi()
        for _ in range(6):
            bo.cap_nhat([self.det()])
        con = [len(bo.cap_nhat([])) for _ in range(nd.GIU_HIEN_THI + 1)]
        self.assertEqual(con, [1] * nd.GIU_HIEN_THI + [0])


class NhieuHinh(unittest.TestCase):
    """Nhiều hình cùng lúc: phải nhận đủ từng hình."""
    DEN = (40, 40, 40)

    def giay(self, ve, x=140, y=60, w=1000, h=600):
        anh = np.full((720, 1280, 3), (75, 95, 115), np.uint8)
        cv2.rectangle(anh, (x, y), (x + w, y + h), (235, 235, 235), -1)
        ve(anh)
        return cv2.GaussianBlur(anh, (5, 5), 0)

    def dem(self, anh):
        return Counter(d["ten"] for d in nd.nhan_khung(anh, nd.tim_cac_giay(anh), nd.tao_cfg())[0])

    def bon(self, anh, x, y, r=45):
        cv2.circle(anh, (x, y), r, self.DEN, 6)
        cv2.rectangle(anh, (x + 3 * r - r, y - r), (x + 4 * r, y + r), self.DEN, 6)
        cv2.rectangle(anh, (x + 5 * r, y - r // 2), (x + 7 * r, y + r // 2), self.DEN, 6)
        cv2.polylines(anh, [np.array([[x + 9 * r, y - r], [x + 10 * r, y + r], [x + 8 * r, y + r]])], True, self.DEN, 6)

    def test_muoi_hai_hinh_tren_mot_to(self):
        anh = self.giay(lambda a: [self.bon(a, 300, y) for y in (160, 340, 520)])
        self.assertEqual(self.dem(anh), Counter({ten: 3 for ten in nd.MAU}))

    def test_hai_to_giay(self):
        def ve(a):
            cv2.rectangle(a, (680, 120), (1220, 600), (235, 235, 235), -1)
            self.bon(a, 125, 350)
            self.bon(a, 745, 350)
        self.assertEqual(self.dem(self.giay(ve, 60, 120, 540, 480)), Counter({ten: 2 for ten in nd.MAU}))

    def test_hinh_long_nhau(self):
        def ve(a):
            cv2.rectangle(a, (400, 140), (840, 580), self.DEN, 7)
            cv2.circle(a, (620, 360), 150, self.DEN, 7)
        self.assertEqual(self.dem(self.giay(ve)), Counter({"Hinh vuong": 1, "Hinh tron": 1}))

    def test_hinh_chong_nhau(self):
        def ve(a):
            cv2.rectangle(a, (400, 250), (620, 470), self.DEN, 7)
            cv2.circle(a, (660, 360), 120, self.DEN, 7)
        self.assertEqual(self.dem(self.giay(ve)), Counter({"Hinh vuong": 1, "Hinh tron": 1}))

    def test_da_giac_nho_khong_thanh_hinh_tron(self):
        def ve(a):
            for x, n in ((400, 5), (640, 6)):
                g = np.arange(n) * 2 * np.pi / n
                cv2.polylines(a, [np.int32(np.c_[x + 45 * np.cos(g), 360 + 45 * np.sin(g)])], True, self.DEN, 5)
        self.assertNotIn("Hinh tron", self.dem(self.giay(ve)))

    def test_theo_doi_hai_hinh_dong_tam(self):
        bo = nd.BoTheoDoi()
        for _ in range(8):
            vets = bo.cap_nhat([dict(ten="Hinh vuong", tam=(100.0, 100.0), area=60000.0),
                                dict(ten="Hinh tron", tam=(101.0, 100.0), area=20000.0)])
        self.assertEqual(sorted(v.ten[0] for v in vets), ["Hinh tron", "Hinh vuong"])


class DanhGia(unittest.TestCase):
    def test_so_khop(self):
        that = Counter({"Hinh tron": 2, "Tam giac": 1})
        doan = Counter({"Hinh tron": 1, "Hinh vuong": 1})
        self.assertEqual(danh_gia.so_khop(that, doan), (1, 2, 1))

    def test_bao_loi_khi_nhan_sai_dinh_dang(self):
        with tempfile.TemporaryDirectory() as d:
            for noi_dung in ("tep,hinh_tron\na.png,1\n",
                             "tep,hinh_tron,hinh_vuong,hinh_chu_nhat,tam_giac\na.png,x,0,0,0\n"):
                (Path(d) / "nhan.csv").write_text(noi_dung, encoding="utf-8")
                with self.assertRaises(ValueError):
                    danh_gia.doc_nhan(Path(d))


if __name__ == "__main__":
    unittest.main()
