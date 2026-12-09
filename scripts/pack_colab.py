"""Đóng gói để đẩy lên Drive (thư mục KLTN) cho notebook Colab.

python -X utf8 scripts/pack_colab.py [--code-only]
  dist/kltn_code.zip → KLTN/code/kltn_code.zip  (scripts, src, configs_1026, tools; thay bản cũ)
  dist/ft_data.zip   → KLTN/data/ft_data.zip    (data/ft/*.jsonl, bộ 721 trang data/baigiai, nhãn data/gt_v3; ảnh ô cắt dựng lại trên Colab)
Bộ 1453 trang đã có sẵn trên Drive (KLTN/data/run1453.zip) nên không đóng lại.
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ["scripts", "src", "configs_1026", "tools", "models",   # models/: checkpoint U-Net bước 2b (không vào git)
        "data/task_context_v1.yaml"]   # bối cảnh đề dev/test (câu nhắc v2), nhỏ nên đi cùng code
DATA = ["data/ft/train.jsonl", "data/ft/dev.jsonl", "data/ft/test.jsonl",
        "data/baigiai/images", "data/baigiai/metadata.csv", "data/baigiai/task_context.yaml",
        "data/gt_v3/final", "data/gt_v3/splits.json", "data/gt_v3/GUIDELINES.md"]
SKIP = {"__pycache__", ".pytest_cache"}


def pack(out: Path, items, compress) -> int:
    n = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compress) as z:
        for item in items:
            p = ROOT / item
            if not p.exists():
                raise SystemExit(f"thiếu {item}")
            for f in ([p] if p.is_file() else sorted(p.rglob("*"))):
                if f.is_file() and not SKIP & set(f.parts):
                    z.write(f, f.relative_to(ROOT).as_posix())
                    n += 1
    print(f"{out.relative_to(ROOT)}: {n} file, {out.stat().st_size / 1e6:.0f} MB")
    return n


EXTRA = ["data/baigiai/labels", "data/baigiai_gt_v2_1/abbreviations.json"]  # infer bộ 721 + chấm semantic trên Colab

UNLABELED = ["data/baigiai_2026_10_26_unlabeled/images", "data/baigiai_2026_10_26_unlabeled/labels",
             "data/baigiai_2026_10_26_unlabeled/metadata.csv", "data/baigiai_2026_10_26_unlabeled/ids.txt",
             "data/baigiai_2026_10_26_unlabeled/snapshot.json"]  # 410 trang chưa nhãn (scripts/build_unlabeled_dataset.py)

def ft_v8_items() -> list[str]:
    """Dữ liệu train v8 cho tools/colab/gemma_lora_train_v8.ipynb (còn trong lịch sử git): ô cắt + trang gạch tổng hợp dựng lại trên Colab
    (tất định), nên chỉ cần ảnh gốc, nhãn, và công thức ngoài đã chọn (ext.jsonl + đúng các ảnh nó dùng)."""
    import json
    items = [p for p in DATA if not p.startswith("data/ft/")]
    ext = ROOT / "data/ft_v8/ext.jsonl"
    if ext.exists():
        items.append("data/ft_v8/ext.jsonl")
        items += [img for line in ext.open(encoding="utf-8") for img in json.loads(line)["images"]]
    else:
        print("chưa có data/ft_v8/ext.jsonl (scripts/external_pool.py rows) → gói không có công thức ngoài")
    # ảnh ô đúng cấu hình cuối cho bench đổi mô hình đọc (scripts/export_v8_final_inputs.py): jsonl + đúng các ảnh nó dùng
    fin = sorted((ROOT / "data/v8_final_inputs").glob("*.jsonl"))
    if fin:
        items += [p.relative_to(ROOT).as_posix() for p in fin]
        have = ("data/baigiai/images/", "data/baigiai_2026_10_26_run1453/")   # trang gốc: đã có trong gói / run1453.zip
        items += sorted({img for p in fin for line in p.open(encoding="utf-8") for img in json.loads(line)["images"]
                         if not img.startswith(have)} - set(items))
    else:
        print("chưa có data/v8_final_inputs (scripts/export_v8_final_inputs.py) → bench sẽ không chấm được")
    return items


def ft_v8_cells_items() -> list[str]:
    """Ô cắt train/dev/synth đã dựng sẵn (data/ft_v8, cùng bộ đã train LoRA Gemma v8) cho notebook Kaggle: khỏi dựng lại
    bằng 4 CPU trong lúc đồng hồ quota GPU vẫn chạy. Trang gốc không gói (đã có trong ft_data_v8.zip / run1453.zip)."""
    import json
    have = ("data/baigiai/images/", "data/baigiai_2026_10_26_run1453/")
    rows = [f"data/ft_v8/{s}.jsonl" for s in ("train", "dev", "synth")]
    return rows + sorted({img for p in rows for line in (ROOT / p).open(encoding="utf-8")
                          for img in json.loads(line)["images"] if not img.startswith(have)})


if __name__ == "__main__":
    pack(ROOT / "dist/kltn_code.zip", CODE, zipfile.ZIP_DEFLATED)
    if "--ft-v8" in sys.argv:   # → KLTN/data/ft_data_v8.zip (+ KLTN/data/ft_v8_cells.zip cho notebook Kaggle)
        pack(ROOT / "dist/ft_data_v8.zip", ft_v8_items(), zipfile.ZIP_STORED)
        if "--kaggle" in sys.argv:
            pack(ROOT / "dist/ft_v8_cells.zip", ft_v8_cells_items(), zipfile.ZIP_STORED)
    elif "--unlabeled" in sys.argv:   # → KLTN/data/unlabeled410.zip (~580MB, PNG đã nén sẵn)
        pack(ROOT / "dist/unlabeled410.zip", UNLABELED, zipfile.ZIP_STORED)
    elif "--extra" in sys.argv:   # → KLTN/data/infer_extra.zip (nhỏ, dùng cho notebooks/03_pipeline_inference/gemma31b_lora_infer_all_2174p.ipynb)
        pack(ROOT / "dist/infer_extra.zip", EXTRA, zipfile.ZIP_DEFLATED)
    elif "--code-only" not in sys.argv:
        pack(ROOT / "dist/ft_data.zip", DATA, zipfile.ZIP_STORED)  # PNG đã nén sẵn
