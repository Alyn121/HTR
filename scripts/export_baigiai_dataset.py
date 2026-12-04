"""Chuyển ground truth bộ ảnh bài làm (htr-anh-bai-lam-2026-09-25) sang định dạng pipeline.

Đầu ra (khớp src/dataset.py: images_dir/{split}/{id}.png + labels_dir/{split}/{id}.txt):
  data/baigiai/images/test/<id>.png      id = tên file gốc, vd lop01_bai01_0001 (đã duy nhất)
  data/baigiai/labels/test/<id>.txt      nhãn cấp TRANG, xem nhan_trang()
  data/baigiai/metadata.csv              sample_id,content_type (phieu_A / phieu_B) → chọn prompt
  data/baigiai/ground_truth.jsonl        bản sao nhãn có cấu trúc (từng câu) để phân tích sâu

Chạy: python scripts/export_baigiai_dataset.py [--src <thư mục htr-anh-bai-lam-2026-09-25>]
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_MAC_DINH = Path.home() / "Downloads" / "htr-anh-bai-lam-2026-09-25"


def nhan_trang(d: dict) -> str:
    """Mỗi câu một khối 'Câu <số>: <nội dung>' theo thứ tự trên phiếu.

    Giữ cả câu trống ('Câu 11:') để model bị phạt nếu bịa chữ vào ô trống.
    Không đưa gach_xoa vào — đúng quy ước GUIDELINES (gạch xoá không thuộc noi_dung).
    """
    khoi = []
    for c in d.get("cau", []):
        so = c.get("so_cau") or "?"
        nd = (c.get("noi_dung") or "").strip()
        khoi.append(f"Câu {so}: {nd}".rstrip())
    return "\n".join(khoi)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC_MAC_DINH)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()

    gt = a.src / "ground_truth" / "ground_truth.jsonl"
    anh_goc = a.src / "htr-anh-bai-lam-2026-09-25"
    out = ROOT / "data" / "baigiai"
    img_dir, lbl_dir = out / "images" / a.split, out / "labels" / a.split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    ds = [json.loads(s) for s in gt.read_text(encoding="utf-8").splitlines() if s.strip()]
    rows, bo = [], 0
    for d in ds:
        if d.get("loi"):
            bo += 1
            continue
        sid = Path(d["file"]).stem
        dich = img_dir / f"{sid}.png"
        if not dich.exists():
            shutil.copy2(anh_goc / d["file"], dich)
        (lbl_dir / f"{sid}.txt").write_text(nhan_trang(d), encoding="utf-8")
        rows.append((sid, f"phieu_{d.get('loai_phieu')}"))

    with open(out / "metadata.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "content_type"])
        w.writerows(rows)
    shutil.copy2(gt, out / "ground_truth.jsonl")
    print(f"xong {len(rows)} ảnh → {out} (bỏ {bo} ảnh lỗi)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
