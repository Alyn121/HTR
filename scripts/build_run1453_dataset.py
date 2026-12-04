"""Dựng bộ chạy inference từ các trang final hợp lệ của baigiai_2026_10_26 (ảnh chụp tại thời điểm chạy).

python -X utf8 scripts/build_run1453_dataset.py
Ra: data/baigiai_2026_10_26_run1453/{images/test,labels/test,metadata.csv,ids.txt,snapshot.json}.
Không tạo task_context.yaml: runner coi file vắng là không có bối cảnh (các lop/bai mới chưa có đề bài).
Nhãn là GT chưa xác minh bởi người (ô ambiguous giữ nguyên) nên CER chỉ để tham khảo.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gt1026_tools as gt  # noqa: E402

OUT = gt.ROOT / "data" / "baigiai_2026_10_26_run1453"


def main() -> int:
    ids = []
    for p in sorted((gt.WORK / "final").glob("*.json")):
        sid = p.stem
        d = gt.load("final", sid)
        if not gt.kiem_tra(d, sid, final=True):
            ids.append((sid, d))
    if not ids:
        raise SystemExit("Không có trang final hợp lệ.")
    (OUT / "images" / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / "test").mkdir(parents=True, exist_ok=True)
    rows, final_sha = [], {}
    for sid, d in ids:
        dst = OUT / "images" / "test" / f"{sid}.png"
        if not dst.exists():
            shutil.copy2(gt.SRC / d["file"], dst)
        (OUT / "labels" / "test" / f"{sid}.txt").write_text(gt.nhan_trang(d), encoding="utf-8")
        rows.append((sid, f"phieu_{d['loai_phieu']}"))
        final_sha[sid] = gt.sha(gt.WORK / "final" / f"{sid}.json")
    with open(OUT / "metadata.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "content_type"])
        w.writerows(rows)
    (OUT / "ids.txt").write_text("\n".join(s for s, _ in rows) + "\n", encoding="utf-8")
    (OUT / "snapshot.json").write_text(json.dumps({
        "pages": len(rows), "source": str(gt.SRC),
        "ids_sha256": hashlib.sha256("\n".join(s for s, _ in rows).encode()).hexdigest(),
        "final_sha256": final_sha,
        "note": "Ảnh chụp các trang final hợp lệ lúc chạy; GT chưa có xác minh của người."}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} trang -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
