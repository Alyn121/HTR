"""Dựng dữ liệu fine-tune từ nhãn gt_v3: mỗi mẫu = đúng một lời gọi suy luận của pipeline v7 (cùng ảnh, cùng prompt).

python -X utf8 scripts/build_ft_dataset.py [--out data/ft] [--splits train,dev,test]

- Ảnh và prompt dựng bằng CHÍNH hàm của runner (crop_blocks / generate_multiscale_tiles / make_prompt), cùng config
  configs_1026/gemma-4-31b-it-vllm.yaml, nên mẫu train khớp từng byte prompt với lúc chạy vLLM.
  Với trang thuộc bộ 1453 có kết quả FP8, so sha256(prompt) và chế độ crops/tiles với predictions.jsonl → in số lệch.
- Bộ 1453 (data/baigiai_2026_10_26_run1453) chạy qua wrapper nên không có task_context; bộ 721 (data/baigiai) có.
- Đầu ra mục tiêu = nhãn render theo định dạng model được yêu cầu: "Câu <số>: <nội dung>", ô trống "[BLANK]".
  Chữ bị gạch KHÔNG có trong mục tiêu (nhãn để riêng ở gach_xoa) → model học bỏ phần gạch.
- Ghi <out>/<split>.jsonl: {id, split, kind, system, prompt, images: [đường dẫn tương đối ROOT], target}.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import run_pipeline_v5 as rp  # noqa: E402  (main() chỉ chạy khi __main__)

CONFIG = ROOT / "configs_1026/gemma-4-31b-it-vllm.yaml"
GT = ROOT / "data/gt_v3/final"
SETS = {"run1453": ROOT / "data/baigiai_2026_10_26_run1453", "baigiai": ROOT / "data/baigiai"}
FP8 = ROOT / "results_1026_vllm/gemma-4-31b-it_fp8_soft1120/predictions.jsonl"


def target_text(page: dict, del_mode: str = "none") -> str:
    """Nhãn → đầu ra thô mong muốn (postprocess của runner bỏ [BLANK] và <del>...</del> khi chấm).
    del_mode:
      - 'none' (mặc định v7): chỉ xuất noi_dung (bỏ gach_xoa).
      - 'tag' (v8 QLoRA v2): bọc các cụm gach_xoa hợp lệ trong <del>...</del> đặt trước noi_dung để model học sinh thẻ <del>.
      - 'strip_prompt': giữ nguyên target sạch như 'none', nhưng đổi câu hướng dẫn trong prompt sang bỏ qua chữ gạch.
    """
    lines = []
    for c in page["cau"]:
        body = unicodedata.normalize("NFC", c.get("noi_dung") or "").strip()
        del_prefix = ""
        if del_mode == "tag":
            gx_list = [
                unicodedata.normalize("NFC", g).strip()
                for g in (c.get("gach_xoa") or [])
                if g and "không đọc" not in g and unicodedata.normalize("NFC", g).strip()
            ]
            if gx_list:
                del_prefix = " ".join(f"<del>{g}</del>" for g in gx_list)
        if del_prefix and body:
            full_body = f"{del_prefix} {body}"
        elif del_prefix and not body:
            full_body = del_prefix
        else:
            full_body = body or "[BLANK]"
        lines.append(f"Câu {c.get('so_cau') or '?'}: {full_body}")
    return "\n".join(lines)


def load_sources():
    meta, ctx = {}, {}
    for name, d in SETS.items():
        rows = {r["sample_id"]: r["content_type"].removeprefix("phieu_")
                for r in csv.DictReader((d / "metadata.csv").open(encoding="utf-8"))}
        keys = {"/".join(s.split("_")[:2]) for s in rows}
        c = rp.load_task_context(d / "task_context.yaml", keys)  # thiếu file → {} (đúng như wrapper chạy bộ 1453)
        for s, kind in rows.items():
            meta[s] = (name, kind)
            ctx[s] = c.get("/".join(s.split("_")[:2]))
    return meta, ctx


def build_one(sid, name, kind, context, cfg, work: Path) -> dict:
    path = SETS[name] / "images/test" / f"{sid}.png"
    crops = rp.crop_blocks(path, work / "blocks")
    trusted = bool(crops) and len(crops) == {"A": 5, "B": 3}[kind]  # giống hệt runner
    extra = crops if trusted else [Path(p) for p in rp.generate_multiscale_tiles(sid, path, work / "tiles", 2, .15)]
    count = len(crops) if trusted else None
    prompt = rp.make_prompt(kind, count, cfg, context)
    rel = lambda p: Path(p).resolve().relative_to(ROOT).as_posix()
    return {"id": sid, "kind": kind, "mode": "crops" if trusted else "tiles", "system": cfg["system_instruction"],
            "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "images": [rel(path)] + [rel(p) for p in extra]}


CONFIG_V8 = ROOT / "configs_1026/gemma-4-31b-it-v8.yaml"
LIVE_V8 = [ROOT / "results_1026_v8/v8_full_20261114" / d / "trace_v8.jsonl" for d in ("run1453", "baigiai")]


def v8_models():
    """Nạp model Stage 2 y như run_pipeline_v8.main(): (logreg, len_model, dl_suite, ngưỡng gợi ý gạch xóa)."""
    from src.cell_flags_v2 import load_v2_models
    from src.dl_models_v8 import load_v8_dl_suite
    mj, npz = ROOT / "src/cell_flags_v2_model.json", ROOT / "src/v8_dl_suite.npz"
    logreg, len_model, th = load_v2_models(mj) if mj.exists() else (None, None, 0.53)
    dl = load_v8_dl_suite(npz) if npz.exists() else None
    return logreg, len_model, dl, (dl[0].threshold if dl is not None else th)


def build_one_v8(sid, path: Path, kind, context, cfg, work: Path, models) -> dict:
    """Mẫu = đúng lời gọi Pass 1 của run_pipeline_v8: ảnh trang + ô cắt blocks_flex (hoặc tiles), prompt + gợi ý động."""
    import run_pipeline_v8 as rp8
    from src.reask_crop_v8 import build_dynamic_page_hint
    logreg, len_model, dl, hint_th = models
    crops, boxes, margin, cell_pils = rp8.run_stage1(sid, kind, path, work)
    trusted = bool(crops)
    _, s2 = rp8.run_stage2(kind, boxes, cell_pils, logreg, len_model, dl)
    extra = crops if trusted else [Path(p) for p in rp.generate_multiscale_tiles(sid, path, work / "tiles", 2, .15)]
    hint = (build_dynamic_page_hint(s2, margin["has_margin_bottom_crop"], crossout_threshold=hint_th)
            if cfg.get("enable_dynamic_cell_hints", True) else "")
    prompt = rp.make_prompt(kind, len(crops) if trusted else None, cfg, context) + hint
    rel = lambda p: Path(p).resolve().relative_to(ROOT).as_posix()
    return {"id": sid, "kind": kind, "mode": "crops" if trusted else "tiles", "system": cfg["system_instruction"],
            "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "images": [rel(path)] + [rel(p) for p in extra], "n_crops": len(crops), "hint": hint}


def live_v8() -> dict:
    """{sample_id: (num_boxes_detected, dynamic_hint_injected)} của lượt v8 thật, để kiểm mẫu train khớp suy luận."""
    out = {}
    for p in LIVE_V8:
        if p.exists():
            for line in p.open(encoding="utf-8"):
                r = json.loads(line)
                out[r["sample_id"]] = (r.get("num_boxes_detected"), r.get("dynamic_hint_injected") or "")
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/ft")
    ap.add_argument("--splits", default="train,dev,test")
    ap.add_argument("--pipeline", default="v7", choices=["v7", "v8"],
                    help="v8 = ảnh/prompt đúng như run_pipeline_v8 (blocks_flex, gợi ý động Stage 2, config v8)")
    ap.add_argument("--workers", type=int, default=8, help="luồng dựng mẫu song song (chỉ --pipeline v8)")
    ap.add_argument("--config", default=None, help="mặc định: config vllm (v7) hoặc gemma-4-31b-it-v8.yaml (v8)")
    ap.add_argument("--del-mode", default="none", choices=["none", "tag", "strip_prompt"],
                    help="none=v7 gốc; tag=chèn <del>{gach_xoa}</del> vào target; strip_prompt=sửa prompt bỏ chữ gạch")
    ap.add_argument("--limit", type=int, help="chỉ vài trang mỗi tập (thử nhanh)")
    args = ap.parse_args()
    args.config = args.config or str((CONFIG_V8 if args.pipeline == "v8" else CONFIG).relative_to(ROOT))
    out = ROOT / args.out
    work = out / "work"
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    if args.pipeline == "v8":
        return main_v8(args, out, work, cfg)
    if args.del_mode == "strip_prompt":
        for k in ("A", "B"):
            if k in cfg.get("prompts", {}):
                cfg["prompts"][k] = cfg["prompts"][k].replace(
                    "Chữ bị gạch hủy: KHÔNG bỏ, mà bọc trong <del>...</del> đúng vị trí",
                    "Chữ bị gạch hủy: BỎ QUA HOÀN TOÀN, tuyệt đối không chép vào bài",
                )
    splits = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
    meta, ctx = load_sources()
    fp8 = {}
    if FP8.exists():
        for line in FP8.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if not r.get("error"):
                fp8[r["sample_id"]] = r
    out.mkdir(parents=True, exist_ok=True)
    for split in args.splits.split(","):
        ids = sorted(splits[split])[: args.limit]
        rows, bad_prompt, bad_mode, checked = [], [], [], 0
        for sid in ids:
            name, kind = meta[sid]
            row = build_one(sid, name, kind, ctx[sid], cfg, work)
            page = json.loads((GT / f"{sid}.json").read_text(encoding="utf-8"))
            row.update(split=split, del_mode=args.del_mode, target=target_text(page, del_mode=args.del_mode))
            if sid in fp8 and args.del_mode == "none" and Path(args.config) == CONFIG.relative_to(ROOT):
                checked += 1
                if fp8[sid]["prompt_sha256"] != row["prompt_sha256"]:
                    bad_prompt.append(sid)
                if fp8[sid].get("mode_used") != row["mode"]:
                    bad_mode.append(sid)
            rows.append(row)
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                            encoding="utf-8")
        n_img = sorted(len(r["images"]) for r in rows)
        print(f"{split}: {len(rows)} mẫu (del_mode={args.del_mode}), ảnh/mẫu {n_img[0]}–{n_img[-1]}, tiles {sum(r['mode'] == 'tiles' for r in rows)}; "
              f"so với FP8 {checked} trang: prompt lệch {len(bad_prompt)}, chế độ lệch {len(bad_mode)} {bad_prompt[:3]}{bad_mode[:3]}")
        if bad_prompt or bad_mode:
            raise SystemExit("Mẫu train KHÁC lời gọi suy luận: dừng, không dùng dữ liệu này.")
    return 0


def main_v8(args, out: Path, work: Path, cfg: dict) -> int:
    from concurrent.futures import ThreadPoolExecutor
    splits = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
    meta, ctx = load_sources()
    models, live = v8_models(), live_v8()
    out.mkdir(parents=True, exist_ok=True)

    def one(sid):
        name, kind = meta[sid]
        row = build_one_v8(sid, SETS[name] / "images/test" / f"{sid}.png", kind, ctx[sid], cfg, work, models)
        page = json.loads((GT / f"{sid}.json").read_text(encoding="utf-8"))
        return {**row, "del_mode": args.del_mode, "target": target_text(page, del_mode=args.del_mode)}

    for split in args.splits.split(","):
        ids = sorted(splits[split])[: args.limit]
        with ThreadPoolExecutor(args.workers) as ex:
            rows = [{**r, "split": split} for r in ex.map(one, ids)]
        checked = [r for r in rows if r["id"] in live]
        bad = [r["id"] for r in checked if (r["n_crops"], r["hint"]) != live[r["id"]]]
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                            encoding="utf-8")
        n_img = sorted(len(r["images"]) for r in rows)
        n_del = sum(r["target"].count("<del>") for r in rows)
        print(f"{split}: {len(rows)} mẫu v8 (del_mode={args.del_mode}, {n_del} cụm <del>), ảnh/mẫu {n_img[0]}–{n_img[-1]}, "
              f"tiles {sum(r['mode'] == 'tiles' for r in rows)}; so với lượt v8 thật {len(checked)} trang: "
              f"lệch số ô/gợi ý {len(bad)} {bad[:3]}", flush=True)
        if bad:
            raise SystemExit("Mẫu train KHÁC lời gọi suy luận v8: dừng, không dùng dữ liệu này.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
