"""Dựng bộ chạy inference cho các trang CHƯA có nhãn của baigiai_2026_10_26 (có trong all_images.txt nhưng chưa vào final).

python -X utf8 scripts/build_unlabeled_dataset.py
Ra: data/baigiai_2026_10_26_unlabeled/{images/test, labels/test, metadata.csv, ids.txt, snapshot.json}.

- Loại phiếu A/B tự nhận từ kích thước ảnh (phiếu A cao ~1800 px, phiếu B cao ~2400–2500 px, cùng rộng ~2300 px).
  Quy tắc được kiểm lại trên toàn bộ trang đã có nhãn (data/baigiai_2026_10_26_run1453/metadata.csv) và dừng nếu có trang sai.
- labels/test chỉ là file rỗng giữ chỗ: runner v5 đọc và băm file nhãn của mọi trang trong metadata. KHÔNG phải ground truth.
- Không tạo task_context.yaml (runner coi file vắng là không có bối cảnh).
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gt1026_tools as gt  # noqa: E402

ROOT = gt.ROOT
OUT = ROOT / "data" / "baigiai_2026_10_26_unlabeled"
LABELED = ROOT / "data" / "baigiai_2026_10_26_run1453"
B_MIN_HEIGHT = 2100  # giữa 1800 (phiếu A) và 2400 (phiếu B)


def sheet_type(path: Path) -> str:
    w, h = Image.open(path).size
    return "B" if h >= B_MIN_HEIGHT else "A"


def check_rule() -> int:
    """Quy tắc kích thước phải đúng 100% trên các trang đã có nhãn."""
    rows = list(csv.DictReader((LABELED / "metadata.csv").open(encoding="utf-8")))
    bad = [r["sample_id"] for r in rows
           if f"phieu_{sheet_type(LABELED / 'images' / 'test' / (r['sample_id'] + '.png'))}" != r["content_type"]]
    if bad:
        raise SystemExit(f"Quy tắc kích thước sai ở {len(bad)}/{len(rows)} trang đã có nhãn, vd {bad[:3]}: không dùng được.")
    return len(rows)


def main() -> int:
    n = check_rule()
    print(f"quy tắc phiếu A/B theo kích thước: đúng {n}/{n} trang đã có nhãn")
    labeled = {p.stem for p in (gt.WORK / "final").glob("*.json")}
    sources = [Path(l.strip()) for l in (gt.WORK / "all_images.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    todo = sorted((p for p in sources if p.stem not in labeled), key=lambda p: p.stem)
    missing = [p for p in todo if not p.exists()]
    if missing:
        raise SystemExit(f"Thiếu {len(missing)} ảnh nguồn, vd {missing[:2]}")
    (OUT / "images" / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / "test").mkdir(parents=True, exist_ok=True)
    rows, sha = [], {}
    for p in todo:
        dst = OUT / "images" / "test" / f"{p.stem}.png"
        if not dst.exists():
            shutil.copy2(p, dst)
        (OUT / "labels" / "test" / f"{p.stem}.txt").write_text("", encoding="utf-8")
        rows.append((p.stem, f"phieu_{sheet_type(dst)}"))
        sha[p.stem] = hashlib.sha256(dst.read_bytes()).hexdigest()
    with open(OUT / "metadata.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "content_type"])
        w.writerows(rows)
    (OUT / "ids.txt").write_text("\n".join(s for s, _ in rows) + "\n", encoding="utf-8")
    kinds = {k: sum(r[1] == k for r in rows) for k in ("phieu_A", "phieu_B")}
    (OUT / "snapshot.json").write_text(json.dumps({
        "pages": len(rows), "kinds": kinds, "rule": f"phiếu B nếu cao >= {B_MIN_HEIGHT}px, ngược lại A",
        "images_sha256": sha, "note": "Trang CHƯA có nhãn; labels/test là file rỗng giữ chỗ, không phải ground truth."},
        ensure_ascii=False, indent=1), encoding="utf-8")
    by_lop = {}
    for s, _ in rows:
        by_lop[s.split("_")[0]] = by_lop.get(s.split("_")[0], 0) + 1
    print(f"{len(rows)} trang -> {OUT}  {kinds}\n{dict(sorted(by_lop.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
