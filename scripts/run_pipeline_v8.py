"""Trình chạy hợp nhất Pipeline OCR v8 (Single-VLM Architecture + 4 DL/ML Specialists + Step-by-Step Traceability).

Hỗ trợ:
  1. Chế độ Suy luận Trực tiếp Đa luồng (Live Single-VLM Inference - có Dynamic Hints & Pass-2 Montage Re-ask trên cùng VLM,
     hỗ trợ `--workers N` cho A100 80GB vLLM continuous batching và tự động chạy tiếp/resume khi bị ngắt giữa chừng):
     python -X utf8 scripts/run_pipeline_v8.py --config configs_1026/gemma-4-31b-it-v8.yaml --openai-base http://localhost:8000/v1 --dataset run1453 --out results_1026_v8/gemma-4-31b-lora --workers 64

  2. Chế độ Nâng cấp & Kiểm toán Offline từ kết quả v7 có sẵn ($0 chi phí API, chỉ chạy Stage 5 — KHÔNG phải v8 đầy đủ):
     python -X utf8 scripts/run_pipeline_v8.py --offline-from results_1026_v7/gemini-3.1-flash-lite/predictions.jsonl --out results_1026_v8/gemini-3.1-flash-lite_offline

Log để biết sai ở bước nào (chế độ live), trong thư mục --out:
  - predictions.jsonl : 1 dòng/trang; trang lỗi có "error" và "failed_stage" = bước hỏng (chạy lại sẽ làm lại trang đó).
  - trace_v8.jsonl    : 1 dòng/trang thành công, đủ dữ liệu từng ô qua Stage 1→5 (đầu vào của inspect_v8_trace.py --run).
  - errors.jsonl      : 1 dòng/trang lỗi kèm bước hỏng + traceback (lỗi xử lý ảnh / model DL / VLM / hậu xử lý).
  - stage_log.jsonl   : 1 dòng/trang tóm tắt từng bước (số ô, cờ, thời gian) để lọc nhanh bằng pandas.
  - run_summary.json  : tổng hợp cuối lượt: số trang OK/lỗi theo bước, số ô hỏi lại/được nhận.
Bước (failed_stage): stage1_layout (cắt ô, lề dưới) · stage2_dl (đặc trưng ảnh + 4 model DL/ML) · stage3_vlm_pass1 ·
stage3_parse · stage4_audit · stage4_vlm_pass2 · stage5_postprocess · write_output.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import hashlib
import io
import json
import math
import mimetypes
import os
import sys
import threading
import time
import traceback
from pathlib import Path

import yaml
from dotenv import load_dotenv
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_pipeline_1026 as rp1026
import run_pipeline_v5 as rp5
from src.blocks_v8 import (
    ALLOWED_BLOCKS,
    bottom_handwriting_extent,
    crop_blocks_flex,
    detect_blocks_flex,
    detect_bottom_margin_overflow,
    inspect_phieu_b_qbox,
)
from src.cell_flags import length_flag, predict_logreg
from src.cell_flags_v2 import extract_cell_features_v2, load_v2_models
from src.cell_zoom import crop_cell_zoom_tiles, should_zoom_cell
from src.dl_models_v8 import (
    extract_dl_cell_features,
    extract_qbox_dl_features,
    load_v8_dl_suite,
)
from src.inference import _build_payload
from src.loop_guard import detect_and_collapse_loop, length_anomaly
from src.pipeline_logger import (
    CellTraceRecord,
    PageTraceRecord,
    Stage1CellTrace,
    Stage2FlagsTrace,
    Stage3Pass1Trace,
    Stage4AuditTrace,
    Stage5PostTrace,
    TraceLogger,
)
from src.postprocess import strip_markup
from src.postprocess_v8 import postprocess_v8_page, v3_canon_cell_with_trace
from src.reask_crop_v8 import (
    accept_or_reject_pass2,
    audit_cell_for_reask,
    build_dynamic_page_hint,
    check_latex_syntax,
    create_reask_montage,
)
from src.som_overlay import render_som_margin_tags
from src.strike_localize import draw_strike_marks, erase_strikes, erase_strikes_on_page, erase_strikes_soft, grow_boxes, localize_strikes
from src.structure import split_answers, validate_structure
from src.tiling import generate_multiscale_tiles

DATASET_PATHS = {
    "run1453": "data/baigiai_2026_10_26_run1453",
    "baigiai": "data/baigiai",
    "unlabeled": "data/baigiai_2026_10_26_unlabeled",
}

REASK_PROMPT = (
    "Ảnh trên ghép các ô trả lời cần kiểm tra kỹ lại ở độ phân giải cao. "
    "Với mỗi vùng `=== VUNG O THU #k ===`, hãy xuất một dòng `Câu <k>: <nội dung chính xác>` (k là số in trên nhãn vùng). "
    "Vùng không có nét viết ghi `Câu <k>: [BLANK]`. "
    "Đặc biệt chú ý: chữ hoặc công thức bị gạch ngang/chéo đè lên BẮT BUỘC bọc trong <del>...</del>; "
    "mọi biểu thức có toán tử bọc trong $...$."
)


def _img_to_png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def load_completed_ids(preds_path: Path) -> set[str]:
    """Đọc các sample_id đã chạy thành công (không có lỗi) từ predictions.jsonl để cho phép chạy tiếp (resume)."""
    done: set[str] = set()
    if not preds_path.exists():
        return done
    for line in preds_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        sid = r.get("sample_id")
        if sid and not r.get("error") and isinstance(r.get("prediction"), str):
            done.add(sid)
        elif sid and r.get("error"):
            done.discard(sid)
    return done


def run_stage1(sid: str, kind: str, image_path: Path, work_dir: Path, prep: bool = False):
    """Stage 1 (xử lý ảnh): tách ô theo khung, kiểm tra bố cục có tin cậy, đo mực tràn lề dưới.

    prep=True (đợt 1, src/page_prep.split_page): trang bộ tách cũ hỏng được thử làm thẳng + luật đường kẻ dự phòng;
    ảnh trang đã dùng để cắt ô (có thể là bản đã làm thẳng) nằm ở margin_info["page_path"], kèm margin_info["layout"].
    prep=False: đúng lượt v8 20261114 (và dữ liệu huấn luyện build_ft_dataset)."""
    if prep:
        from src.page_prep import split_page
        boxes, image_path, layout = split_page(image_path, kind, work_dir)
        if layout["layout"] == "flex":
            crops = crop_blocks_flex(image_path, work_dir / "blocks")
        else:
            crops = []
            if len(boxes) in ALLOWED_BLOCKS.get(kind, (2, 3, 5)):
                d = work_dir / "blocks_prep" / image_path.stem
                d.mkdir(parents=True, exist_ok=True)
                with Image.open(image_path) as page:
                    for i, (y0, y1) in enumerate(boxes):
                        page.crop((0, y0, page.width, y1)).save(d / f"b{i:02d}.png")
                        crops.append(d / f"b{i:02d}.png")
    else:
        boxes = detect_blocks_flex(image_path)
        crops = crop_blocks_flex(image_path, work_dir / "blocks") if boxes else []
        layout = {"layout": "flex"}
    trusted = bool(crops) and len(crops) in ALLOWED_BLOCKS.get(kind, (2, 3, 5))
    margin_info = detect_bottom_margin_overflow(image_path, boxes if trusted else None)
    margin_info = {**margin_info, "page_path": str(image_path), "layout": layout["layout"]}
    cell_pils: list[Image.Image] = []
    if trusted:
        for cp in crops:
            with Image.open(cp) as im:
                cell_pils.append(im.copy())
    return (crops if trusted else []), boxes, margin_info, cell_pils


def run_stage2(kind: str, boxes, cell_pils, logreg_model, len_model, dl_suite):
    """Stage 2 (model DL/ML phụ trợ): QBox Phiếu B, xác suất gạch xóa, ô trống, độ dài kỳ vọng — từng ô."""
    strike_mlp, blank_mlp, qbox_mlp, len_reg = dl_suite if dl_suite is not None else (None, None, None, None)
    s1_traces: list[Stage1CellTrace] = []
    s2_traces: list[Stage2FlagsTrace] = []
    for idx, cell_im in enumerate(cell_pils):
        if kind == "B":
            qbox = inspect_phieu_b_qbox(cell_im)
            if qbox_mlp is not None:
                q_prob = float(qbox_mlp.predict_proba(extract_qbox_dl_features(cell_im))[0])
                has_q = bool(qbox["has_handwritten_qnum"] or q_prob >= qbox_mlp.threshold)
                q_conf = round(max(float(qbox["qbox_ink_ratio"]), q_prob), 4)
            else:
                has_q, q_conf = bool(qbox["has_handwritten_qnum"]), float(qbox["qbox_ink_ratio"])
        else:
            has_q, q_conf = True, 1.0
        y0, y1 = boxes[idx] if idx < len(boxes) else (0, cell_im.height)
        s1_traces.append(Stage1CellTrace(bbox=(0, y0, cell_im.width, y1), is_margin_overflow=False,
                                         qbox_pred="has_ink" if has_q else "blank", qbox_conf=q_conf))

        if strike_mlp is not None:
            f65, info = extract_dl_cell_features(cell_im)
            prob = float(strike_mlp.predict_proba(f65)[0])
            b_prob = float(blank_mlp.predict_proba(f65)[0]) if blank_mlp is not None else 0.0
            is_blank = bool(info["blank_candidate"] or (blank_mlp is not None and b_prob >= blank_mlp.threshold))
            exp_log = (float(len_reg.predict(info["ink_pixels"], info["ink_ratio"], prob,
                                             info["strike_span_width_ratio"])[0])
                       if (len_reg is not None and info["ink_pixels"] > 0) else 0.0)
        else:
            f29, info = extract_cell_features_v2(cell_im)
            prob = float(predict_logreg(logreg_model, f29[None, :])[0]) if logreg_model is not None else 0.0
            is_blank = bool(info["blank_candidate"])
            exp_log = (float(len_model["a"] + len_model["b"] * math.log1p(info["ink_pixels"]))
                       if (len_model is not None and info["ink_pixels"] > 0) else 0.0)

        s2_traces.append(Stage2FlagsTrace(
            ink_ratio=info["ink_ratio"], ink_pixels=info["ink_pixels"], crossout_prob=round(prob, 4),
            cc_strike_count=info["cc_strike_count"], strike_span_width_ratio=info["strike_span_width_ratio"],
            double_line_strike=info["double_line_strike"], expected_log_chars=round(exp_log, 3),
            blank_candidate=is_blank))
    return s1_traces, s2_traces


def cell_length_flag(s2: Stage2FlagsTrace, n_chars: int, len_reg, len_model) -> str:
    """"ngan"/"dai"/"" — độ dài đọc được lệch xa lượng mực. (Bản cũ gọi len_reg.flag(): hàm không tồn tại.)"""
    if s2.ink_pixels <= 0:
        return ""
    if len_reg is not None:
        _, flag = len_reg.flag_cell(s2.ink_pixels, s2.ink_ratio, s2.crossout_prob, s2.strike_span_width_ratio, n_chars)
        return flag
    if len_model:
        return length_flag(len_model, s2.ink_pixels, n_chars)
    return ""


def per_cell_deleted(raw_pass1: str, clean_heads: list[str]) -> list[list[str]]:
    """Chữ trong <del> của TỪNG ô (bản cũ dồn cả trang vào ô 0 → DEL_MISS bật oan ở mọi ô còn lại).
    Ghép ô thô với ô sạch theo thứ tự; số ô lệch thì ghép theo header trùng đầu tiên chưa dùng."""
    raw_cells, _ = split_answers(rp1026.pre_fix(raw_pass1 or ""))
    raw_del = [strip_markup(f"Câu {h}: {b}")[1].get("deleted", []) for h, b in raw_cells]
    if len(raw_cells) == len(clean_heads):
        return raw_del
    out: list[list[str]] = []
    used: set[int] = set()
    for h in clean_heads:
        j = next((i for i, (rh, _) in enumerate(raw_cells) if i not in used and rh == h), None)
        if j is None:
            out.append([])
        else:
            used.add(j)
            out.append(raw_del[j])
    return out


def parse_pass2(raw_pass2: str, flagged_indices: list[int]) -> dict[int, tuple[str, list[str]]]:
    """Ánh xạ kết quả hỏi lại về đúng ô theo số k trên nhãn `VUNG O THU #k` (k = cell_idx + 1);
    model không ghi đúng số thì ghép theo thứ tự. Trả {cell_idx: (body_sạch, deleted)}."""
    cells, _ = split_answers(rp1026.pre_fix(raw_pass2 or ""))
    parsed: list[tuple[str, str, list[str]]] = []
    for h, b in cells:
        clean, mk = strip_markup(f"Câu {h}: {b}")
        sub, _ = split_answers(clean)
        parsed.append((h, sub[0][1] if sub else "", mk.get("deleted", [])))
    wanted = set(flagged_indices)
    by_num = {int(h) - 1: (b, d) for h, b, d in parsed if h.isdigit() and int(h) - 1 in wanted}
    if by_num and len(by_num) == len(parsed):
        return by_num
    return {ci: (b, d) for ci, (_, b, d) in zip(flagged_indices, parsed)}


def run_offline_upgrade(in_jsonl: Path, out_dir: Path, model_override: str = "") -> int:
    """Chế độ Offline ($0 API): chỉ áp hậu xử lý Stage 5 lên predictions.jsonl có sẵn (KHÔNG chạy Stage 1–4)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_preds_path = out_dir / "predictions.jsonl"
    logger = TraceLogger(out_dir / "trace_v8.jsonl")

    upgraded_rows = []
    for line in in_jsonl.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        sid = r["sample_id"]
        model_name = model_override or r.get("model_name", "unknown")
        kind = r.get("phieu") or "A"
        content_type = f"phieu_{kind}"

        if r.get("error") or not isinstance(r.get("prediction"), str):
            upgraded_rows.append(r)
            continue

        t0 = time.monotonic()
        raw_pred = r.get("raw_prediction") or r["prediction"]
        clean_v8, post_info = postprocess_v8_page(raw_pred, content_type=content_type, enable_wrap_math=True,
                                                  base_v7_pred=r["prediction"])
        repaired = validate_structure(clean_v8, r.get("expected_cells"))
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

        new_r = dict(r)
        new_r["variant"] = f"{r.get('variant', 'v7')}+v8post"
        new_r["prediction_v7"] = r["prediction"]
        new_r["prediction"] = repaired.text
        new_r["markup"] = post_info["markup"]
        upgraded_rows.append(new_r)

        s3_cells, _ = split_answers(r["prediction"])
        page_trace = PageTraceRecord(sample_id=sid, model=model_name, loai_phieu=kind,
                                     timing_ms={"stage5_postprocess": elapsed_ms},
                                     num_boxes_detected=len(s3_cells), page_flags=repaired.flags)
        for idx, item in enumerate(post_info["cells_post"]):
            s3_b = s3_cells[idx][1] if idx < len(s3_cells) else item["before_canon"]
            latex_ok, dollar_ok = check_latex_syntax(s3_b)
            page_trace.cells.append(CellTraceRecord(
                cell_idx=idx, so_cau_final=item["so_cau"],
                stage3=Stage3Pass1Trace(so_cau_raw=item["so_cau"], raw_body=s3_b, clean_body=s3_b,
                                        latex_balanced=latex_ok, dollar_balanced=dollar_ok),
                stage5=Stage5PostTrace(before_canon=item["before_canon"], after_canon=item["after_canon"],
                                       applied_rules=item["applied_rules"],
                                       rollback_triggered=item["rollback_triggered"],
                                       rollback_reason=item["rollback_reason"])))
        logger.log_page(page_trace)

    with out_preds_path.open("w", encoding="utf-8") as f:
        for row in upgraded_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    trace_path = logger.flush()
    print(f"Upgraded {len(upgraded_rows)} records -> {out_preds_path}")
    print(f"Step-by-step trace written to -> {trace_path}")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs_1026/gemini-3.1-flash-lite-v8.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--offline-from", help="predictions.jsonl có sẵn: chỉ chạy lại Stage 5 offline ($0 API)")
    ap.add_argument("--dataset", default="run1453", choices=list(DATASET_PATHS))
    ap.add_argument("--ids", help="File danh sách sample_id cần chạy")
    ap.add_argument("--data-root", help="Thư mục dữ liệu khác (có metadata.csv và images/test/), vd một tình huống "
                                        "của data/case_suite; mặc định theo --dataset")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=0, help="Số luồng xử lý song song (0 = lấy từ config hoặc 16)")
    ap.add_argument("--openai-base", help="URL server OpenAI-compatible (vLLM) nếu chạy Gemma-4")
    ap.add_argument("--use-som", action="store_true", help="Vẽ nhãn [#1]..[#K] ở lề trái ảnh toàn trang")
    ap.add_argument("--verbose-stages", action="store_true", help="In thêm 1 dòng/bước/trang")
    ap.add_argument("--strike-mode", choices=("off", "del", "mark", "erase"), default="del",
                    help="Bước 2b (src/strike_localize). del (mặc định) = khoanh khung đỏ ở mọi ô có P ConvMLP >= ngưỡng gợi "
                         "ý, nhắc mô hình TỰ KIỂM TRA từng khung theo độ tin cậy (cao: P >= --strike-min-prob, thấp: dưới) "
                         "rồi bọc <del>…</del> nếu đúng là gạch (hậu xử lý bỏ phần này); mark = khoanh và nhắc không chép; "
                         "erase = tô màu nền lên đoạn bị gạch (mark/erase chỉ khoanh ô P >= --strike-min-prob). Cả ba thay "
                         "luật lời nhắc cũ. off = đúng lượt v8 20261114")
    ap.add_argument("--erase-page", action=argparse.BooleanOptionalAction, default=False,
                    help="Chỉ với --strike-mode erase: che vùng gạch cả trên ẢNH TRANG gửi kèm, không chỉ ảnh từng ô "
                         "(lượt 20261119 chỉ che ảnh ô nên mô hình vẫn đọc lại chữ gạch từ ảnh trang)")
    ap.add_argument("--strike-ckpt", default=None,
                    help="checkpoint U-Net bước 2b (kèm .json ngưỡng cùng tên); mặc định models/strike_seg_unet_r18.pt "
                         "(v1). v2: models/strike_seg_unet_r18_v2.pt (nét mảnh/dài + mẫu âm gạch chân, ít che nhầm hơn)")
    ap.add_argument("--erase-grow", action=argparse.BooleanOptionalAction, default=False,
                    help="Chỉ với --strike-mode erase: nới khung NÉT DÀI chắc (mean >= 0,9, rộng >= 3 × cao) ra hết các "
                         "khối mực nét chạm (src.strike_localize.grow_boxes) để che cả phần trên/dưới chữ bị gạch")
    ap.add_argument("--erase-th", type=float, default=None,
                    help="Chỉ với --strike-mode erase: ngưỡng điểm ô để che (mặc định = ngưỡng 'tin cậy cao' th_high của "
                         "U-Net, 0,885). Hạ xuống che được nét gạch mảnh nhưng dễ che nhầm chữ đúng; chọn trên dev")
    ap.add_argument("--strike-from",
                    help="predictions.jsonl của một lượt đã chạy U-Net (vd v9_full_erase_20261119/report/merged): DÙNG LẠI "
                         "điểm và khung gạch đã lưu của từng trang thay vì chạy U-Net (không cần torch). U-Net tất định trên "
                         "cùng ảnh ô nên vùng che giống hệt lượt gốc → so sánh mô hình đọc khác (Gemini) trên cùng đầu vào")
    ap.add_argument("--save-inputs", action=argparse.BooleanOptionalAction, default=True,
                    help="Lưu ảnh thực sự gửi Gemma vào <out>/inputs/<trang>/ (JPEG; trang chỉ khi đã đổi). Dev ~70 MB")
    ap.add_argument("--strike-model", choices=("unet", "rules"), default="unet",
                    help="Bước 2b: unet = src/strike_seg (U-Net quyết định ô có gạch + khung, ngưỡng chọn trên dev trong "
                         "models/strike_seg_unet_r18.json); rules = ConvMLP + src/strike_localize. unet tự quay về rules nếu "
                         "thiếu torch hoặc checkpoint")
    ap.add_argument("--strike-min-prob", type=float, default=0.8,
                    help="Ngưỡng 'tin cậy cao' của ConvMLP cho khung gạch. 0,8 chọn trên train+dev ưu tiên precision: ô có "
                         "khung đúng 95,8%% train+dev, 90,1%% test (0,5: 85,9%% / 75,5%%)")
    ap.add_argument("--page-prep", action=argparse.BooleanOptionalAction, default=True,
                    help="Đợt 1 (src/page_prep): trang bộ tách ô cũ hỏng được làm thẳng + luật đường kẻ dự phòng (cứu 71/79 "
                         "trang, đúng số ô theo nhãn, 0 trang sai); trang đã tách được giữ nguyên. --no-page-prep = lượt 20261114")
    ap.add_argument("--merge-margin", action=argparse.BooleanOptionalAction, default=True,
                    help="Kéo dài ảnh ô câu cuối xuống tới nét chữ thấp nhất dưới đáy bảng "
                         "(src/blocks_v8.bottom_handwriting_extent) để mô hình thấy đủ chữ tràn lề; KHÔNG nối chữ đó vào câu "
                         "cuối, vẫn chép thành khối ngoài khung (`Câu N:`/`Câu ?:`) như nhãn. --no-merge-margin = lượt 20261114")
    ap.add_argument("--length-hints", action="store_true", default=False,
                    help="Bơm gợi ý độ dài ước lượng theo mật độ mực (Stage 2) vào câu nhắc để giảm lặp và sót dòng")
    ap.add_argument("--erase-soft", action="store_true", default=False,
                    help="Chỉ với --strike-mode erase: che mềm mức điểm ảnh từ bản đồ xác suất U-Net thay vì khung chữ nhật")
    ap.add_argument("--zoom-long-cells", action="store_true", default=False,
                    help="Cắt thêm các dải ngang phóng to cho ô dài/nhiều công thức để giữ nguyên độ phân giải")
    ap.add_argument("--zoom-min-height", type=int, default=420,
                    help="Chiều cao tối thiểu (px) để kích hoạt cắt dải phóng to cho ô")
    ap.add_argument("--zoom-min-expected", type=float, default=250.0,
                    help="Độ dài ký tự ước lượng tối thiểu để kích hoạt cắt dải phóng to cho ô")
    ap.add_argument("--loop-fallback-temp", type=float, default=0.0,
                    help="Nếu > 0 và Pass 1 dính lặp vô hạn, thử gọi lại 1 lần với temperature này và repetition_penalty=1.05")
    args = ap.parse_args()

    out_dir = ROOT / args.out
    if args.offline_from:
        return run_offline_upgrade(ROOT / args.offline_from, out_dir)

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    default_workers = int(cfg.get("workers") or cfg.get("max_concurrency") or 16)
    if args.workers > 0:
        cfg["max_concurrency"] = args.workers
    else:
        cfg["max_concurrency"] = default_workers
    out_dir.mkdir(parents=True, exist_ok=True)

    model_json = ROOT / "src/cell_flags_v2_model.json"
    logreg_model, len_model, cross_th = load_v2_models(model_json) if model_json.exists() else (None, None, 0.53)
    dl_npz = ROOT / "src/v8_dl_suite.npz"
    dl_suite = load_v8_dl_suite(dl_npz) if dl_npz.exists() else None
    strike_seg = None
    reuse_strikes, reuse_th = None, None
    if args.strike_from:
        if args.strike_mode == "off" or args.erase_th is not None:
            ap.error("--strike-from cần --strike-mode khác off và không dùng cùng --erase-th (khung đã lọc theo ngưỡng gốc)")
        reuse_strikes = {}
        for line in Path(args.strike_from).read_text(encoding="utf-8-sig").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not r.get("error") and "strike_boxes" in r:
                reuse_strikes[r["sample_id"]] = (r.get("strike_scores") or [], r["strike_boxes"])
        seg_cfg = json.loads((ROOT / "models/strike_seg_unet_r18.json").read_text(encoding="utf-8"))
        reuse_th = (float(seg_cfg["th"]), float(seg_cfg["th_high"]))
        print(f"Bước 2b: dùng lại khung gạch của {len(reuse_strikes)} trang từ {args.strike_from} "
              f"(ngưỡng {reuse_th[0]}/{reuse_th[1]})", flush=True)
    elif args.strike_mode != "off" and args.strike_model == "unet":
        from src.strike_seg import CKPT, StrikeSeg
        strike_ckpt = ROOT / args.strike_ckpt if args.strike_ckpt else CKPT
        strike_seg = StrikeSeg.load(strike_ckpt)
        print(f"Bước 2b: U-Net trên {strike_seg.device}, ngưỡng {strike_seg.th}/{strike_seg.th_high}" if strike_seg else
              "Bước 2b: KHÔNG nạp được U-Net (thiếu torch hoặc models/strike_seg_unet_r18.pt) → dùng luật", flush=True)
    # Không trộn chế độ trong một thư mục kết quả: ghi chế độ chạy; chạy tiếp mà chế độ khác thì dừng (trang đã xong
    # sẽ bị bỏ qua và lẫn với trang chạy theo chế độ mới).
    run_mode = {"config": args.config, "page_prep": args.page_prep, "merge_margin": args.merge_margin,
                "strike_mode": args.strike_mode,
                "strike_model": ("unet" if strike_seg is not None else "rules") if args.strike_mode != "off" else "off",
                "strike_min_prob": args.strike_min_prob, "pass2": bool(cfg.get("enable_pass2_reask", True)),
                "use_som": args.use_som}
    if (args.erase_page or args.erase_grow or args.erase_soft or args.erase_th is not None) and args.strike_mode != "erase":
        ap.error("--erase-page / --erase-grow / --erase-soft / --erase-th chỉ dùng với --strike-mode erase")
    if args.erase_grow:
        run_mode["erase_grow"] = True
    if args.erase_soft:
        run_mode["erase_soft"] = True
    if args.zoom_long_cells:
        run_mode["zoom_long_cells"] = True
    # chỉ ghi khi khác mặc định để thư mục của lượt cũ (không có hai khoá này) vẫn chạy tiếp được
    if args.erase_page:
        run_mode["erase_page"] = True
    if args.erase_th is not None:
        run_mode["erase_th"] = args.erase_th
    if reuse_strikes is not None:
        run_mode["strike_model"] = "unet_reused"
        run_mode["strike_from"] = str(args.strike_from)
        run_mode["unet"] = {"th": reuse_th[0], "th_high": reuse_th[1]}
    if strike_seg is not None:
        hash_src = strike_ckpt if strike_ckpt.is_file() else strike_ckpt.with_suffix(".json")
        run_mode["unet"] = {"sha256": hashlib.sha256(hash_src.read_bytes()).hexdigest()[:16],
                            "th": strike_seg.th, "th_high": strike_seg.th_high}
        if args.strike_ckpt:
            run_mode["unet"]["ckpt"] = args.strike_ckpt
    mode_path = out_dir / "run_mode.json"
    if (out_dir / "predictions.jsonl").exists():
        # thư mục có kết quả mà không có run_mode.json = lượt chạy trước khi có cơ chế này (vd v8_full_20261114)
        old_mode = (json.loads(mode_path.read_text(encoding="utf-8")) if mode_path.exists()
                    else {"ghi_chu": "lượt cũ, không ghi chế độ chạy"})
        if old_mode != run_mode:
            raise SystemExit(f"{out_dir} đã có kết quả chạy theo chế độ khác:\n  cũ:  {old_mode}\n  mới: {run_mode}\n"
                             "Đổi --out (RUN_ID) để chạy chế độ mới; không trộn hai chế độ trong một thư mục.")
    mode_path.write_text(json.dumps(run_mode, ensure_ascii=False, indent=1), encoding="utf-8")
    if dl_suite is not None:
        cross_th = dl_suite[0].threshold
    len_reg = dl_suite[3] if dl_suite is not None else None

    # Ngưỡng trong config chỉ dùng khi ghi số; null = ngưỡng đã chọn trên dev của chính model Stage 2 đang nạp
    # (0,53/0,55 cũ là của LogReg; áp cho MLP v8 thì lệch thang xác suất).
    hint_th = float(cfg["crossout_hint_threshold"]) if cfg.get("crossout_hint_threshold") is not None else cross_th
    reask_th = float(cfg["crossout_reask_threshold"]) if cfg.get("crossout_reask_threshold") is not None else cross_th

    data_root = ROOT / (args.data_root or DATASET_PATHS[args.dataset])
    metadata = {r["sample_id"]: r["content_type"].removeprefix("phieu_")
                for r in csv.DictReader((data_root / "metadata.csv").open(encoding="utf-8-sig"))}
    image_dir = data_root / "images/test"
    valid_keys = {"/".join(s.split("_")[:2]) for s in metadata}
    if cfg.get("task_context"):   # file bối cảnh dùng chung nhiều bộ dữ liệu (vd data/task_context_v1.yaml)
        ctx_path = ROOT / cfg["task_context"]
        if not ctx_path.exists():
            raise SystemExit(f"Không thấy task_context: {ctx_path}")
        raw = yaml.safe_load(ctx_path.read_text(encoding="utf-8")) or {}
        task_ctx = rp5.load_task_context(ctx_path, set(raw))   # kiểm định dạng mọi đề
        task_ctx = {k: v for k, v in task_ctx.items() if k in valid_keys}   # bộ dữ liệu này chỉ cần các đề nó có
    else:
        ctx_path = data_root / "task_context.yaml"
        task_ctx = (rp5.load_task_context(ctx_path, valid_keys)
                    if (cfg.get("use_task_context") and ctx_path.exists()) else {})

    all_ids = sorted(metadata)
    if args.ids:
        req = set((ROOT / args.ids).read_text(encoding="utf-8").split())
        all_ids = [s for s in all_ids if s in req]
    if args.limit:
        all_ids = all_ids[: args.limit]

    preds_path = out_dir / "predictions.jsonl"
    trace_path = out_dir / "trace_v8.jsonl"
    errors_path = out_dir / "errors.jsonl"
    stage_log_path = out_dir / "stage_log.jsonl"
    done_ok = load_completed_ids(preds_path)
    todo_ids = [s for s in all_ids if s not in done_ok]
    print(f"[v8 Runner] model={cfg['model']} dataset={args.dataset} | tổng={len(all_ids)} | đã xong={len(done_ok)} "
          f"| cần chạy={len(todo_ids)} | Stage2={'DL suite (v8_dl_suite.npz)' if dl_suite else 'LogReg v2'} "
          f"| ngưỡng gạch xóa: gợi ý={hint_th:.3f}, hỏi lại={reask_th:.3f} "
          f"| pass2={'ON' if cfg.get('enable_pass2_reask', True) else 'OFF'}", flush=True)
    if not todo_ids:
        print("[v8 Runner] Toàn bộ trang đã hoàn thành từ trước. Bỏ qua suy luận!", flush=True)
        return 0

    load_dotenv(ROOT / ".env")
    if args.openai_base:
        os.environ.setdefault("GEMINI_API_KEY", "vllm-local")

    ns = {
        "_post": rp1026.openai_post(args.openai_base) if args.openai_base else rp5._post,
        "_read_error": rp5._read_error,
        "_extract_text": rp5._extract_text,
        "urllib": rp5.urllib,
        "json": json,
    }
    client = rp5.BoundedClient(cfg)
    client.redo_on_bad = True
    write_lock = threading.Lock()
    progress = [len(done_ok)]
    total_count = len(all_ids)
    summary: collections.Counter = collections.Counter()

    def _append(path: Path, obj: dict) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def _say(sid: str, stage: str, msg: str) -> None:
        if args.verbose_stages:
            print(f"    {sid} [{stage}] {msg}", flush=True)

    def process_one_page(sid: str) -> bool:
        kind = metadata[sid]
        img_path = image_dir / f"{sid}.png"
        timings: dict[str, float] = {}
        stage = "stage1_layout"
        info1: dict = {}
        try:
            # --- STAGE 1: xử lý ảnh (tách ô, lề dưới) ---
            if not img_path.exists():
                raise FileNotFoundError(f"không có ảnh {img_path.relative_to(ROOT)}")
            t = time.monotonic()
            crops, boxes, margin_info, cell_pils = run_stage1(sid, kind, img_path, out_dir, prep=args.page_prep)
            img_path = Path(margin_info["page_path"])   # ảnh đã làm thẳng nếu trang được cứu: toạ độ ô khớp ảnh này
            timings["stage1_layout_ms"] = round((time.monotonic() - t) * 1000.0, 2)
            trusted = bool(crops)
            _say(sid, stage, f"boxes={len(boxes)} trusted={trusted} margin={margin_info['has_margin_bottom_crop']}")

            # --- STAGE 2: model DL/ML phụ trợ ---
            stage = "stage2_dl"
            t = time.monotonic()
            s1_traces, s2_traces = run_stage2(kind, boxes, cell_pils, logreg_model, len_model, dl_suite)
            timings["stage2_dl_ms"] = round((time.monotonic() - t) * 1000.0, 2)
            n_cross = sum(s.crossout_prob >= hint_th for s in s2_traces)
            _say(sid, stage, f"cells={len(s2_traces)} crossout>=th={n_cross} blank={sum(s.blank_candidate for s in s2_traces)}")

            # --- STAGE 2b: kéo dài ô cuối (lề dưới) + phát hiện gạch (U-Net/luật), dựng ảnh gửi mô hình ---
            stage = "stage2b_strike_margin"
            t = time.monotonic()
            extra_paths = (crops if trusted else
                           [Path(p) for p in generate_multiscale_tiles(sid, img_path, out_dir / "tiles", 2, 0.15)])
            count = len(crops) if trusted else None
            if args.use_som and boxes:
                with Image.open(img_path) as full_im:
                    main_bytes = _img_to_png_bytes(render_som_margin_tags(full_im, boxes, margin_info.get("margin_bbox")))
            else:
                main_bytes = img_path.read_bytes()
            images_payload = [(main_bytes, "image/png")] + [
                (p.read_bytes(), mimetypes.guess_type(p)[0] or "image/png") for p in extra_paths]
            # Bước 2b + ghép lề: dựng lại ảnh từng ô trong bộ nhớ (chỉ khi tách ô tin cậy)
            strike_boxes: list[list[dict]] = []
            strike_p: list[float] = []
            seg_preds: list[tuple[float, object, float]] = []
            margin_into = None
            zoom_notes: list[str] = []
            if trusted and (args.strike_mode != "off" or args.merge_margin or args.zoom_long_cells):
                cell_imgs = [im.convert("RGB") for im in cell_pils]
                if args.merge_margin and boxes:
                    # KÉO DÀI ảnh ô câu cuối xuống tới dòng mực viết tay thấp nhất dưới bảng (đã loại ô vuông đen in sẵn,
                    # vết gấp, dòng kẻ) để mô hình nhìn rõ chữ tràn lề; chữ đó vẫn chép riêng, không nối vào câu cuối.
                    ext = bottom_handwriting_extent(img_path, boxes)
                    if ext["has_ink"]:
                        with Image.open(img_path) as full_im:
                            cell_imgs[-1] = full_im.convert("RGB").crop((0, boxes[-1][0], full_im.width, ext["y_end"]))
                        margin_into = len(cell_imgs) - 1
                if args.strike_mode != "off":
                    # Ô nào có gạch (điểm p) + CHỖ gạch (khung). del: khoanh mọi ô p >= lo, mô hình tự kiểm tra theo độ
                    # tin cậy (cao: p >= hi); mark/erase (bỏ chữ trong khung) chỉ khoanh ô p >= hi. Ô p >= lo mà không
                    # khoanh được vào plain_cells (nhắc chung).
                    if reuse_strikes is not None:
                        # khung đã lưu từ lượt U-Net gốc (đã lọc theo ngưỡng của chế độ gốc); trang không có hoặc lệch số ô
                        # thì không che, không nhắc theo khung (ghi lại để đếm)
                        lo, hi = reuse_th
                        rec = reuse_strikes.get(sid)
                        if rec and len(rec[1]) == len(cell_pils):
                            strike_p = [float(p) for p in rec[0]] or [0.0] * len(cell_pils)
                            strike_boxes = [[{"bbox": tuple(b)} for b in bs] for bs in rec[1]]
                        else:
                            strike_p, strike_boxes = [0.0] * len(cell_pils), [[] for _ in cell_pils]
                            _say(sid, stage, f"strike_from: không có khung khớp ({'thiếu trang' if not rec else 'lệch số ô'})")
                    elif strike_seg is not None:
                        # U-Net (src/strike_seg): test 376 ô có vùng đúng / 151 sai ở p >= th; ConvMLP + luật: 131/45
                        lo, hi = strike_seg.th, strike_seg.th_high
                        if args.erase_th is not None:
                            hi = args.erase_th
                        # chạy trên ô GỐC (chưa kéo dài phủ lề: vùng dưới bảng có ô vuông đen canh trang, ngoài phân
                        # phối huấn luyện); ô kéo dài cùng gốc toạ độ nên khung vẽ lên nó vẫn đúng chỗ
                        if args.erase_soft:
                            from src.strike_seg import mask_boxes as _unet_mask_boxes
                            seg_preds = [strike_seg.predict(im) for im in cell_pils]
                            strike_p = [p for p, _, _ in seg_preds]
                            box_th = lo if args.strike_mode == "del" else hi
                            strike_boxes = [
                                _unet_mask_boxes(pm, sc, th=strike_seg.pix_th, min_px=strike_seg.min_px, min_mean=strike_seg.min_mean)
                                if p >= box_th else []
                                for p, pm, sc in seg_preds
                            ]
                        else:
                            seg_out = [strike_seg.cell(im) for im in cell_pils]
                            strike_p = [p for p, _ in seg_out]
                            box_th = lo if args.strike_mode == "del" else hi
                            strike_boxes = [b if p >= box_th else [] for p, b in seg_out]
                    else:
                        lo, hi = hint_th, (args.erase_th if args.erase_th is not None else args.strike_min_prob)
                        strike_p = [s.crossout_prob for s in s2_traces]
                        box_th = lo if args.strike_mode == "del" else max(lo, hi)
                        # luật gạch ngắn (khung sai ở gạch ngang của T/t/đ, số 4/7) chỉ chạy ở ô ConvMLP chắc chắn:
                        # ô test có khung đúng/sai: luật cũ 74/24 -> chính sách này 131/45 (bật ở mọi mức: 154/94)
                        strike_boxes = [localize_strikes(im, short=strike_p[i] >= hi)
                                        if (i < len(strike_p) and strike_p[i] >= box_th)
                                        else [] for i, im in enumerate(cell_pils)]
                    if args.erase_grow:   # nới khung nét dài chắc thành khung chữ bị gạch (trên ô gốc, cùng toạ độ)
                        strike_boxes = [grow_boxes(cell_pils[i], [b for b in bs if b.get("mean", 1.0) >= 0.9])
                                        + [b for b in bs if b.get("mean", 1.0) < 0.9] if bs else bs
                                        for i, bs in enumerate(strike_boxes)]
                    if args.erase_soft and seg_preds:
                        cell_imgs = [
                            erase_strikes_soft(im, seg_preds[i][1], seg_preds[i][2], th=strike_seg.pix_th)
                            if (i < len(strike_p) and strike_p[i] >= hi)
                            else im
                            for i, im in enumerate(cell_imgs)
                        ]
                    else:
                        draw = erase_strikes if args.strike_mode == "erase" else draw_strike_marks
                        cell_imgs = [draw(im, b) if b else im for im, b in zip(cell_imgs, strike_boxes)]
                    if args.erase_page and any(strike_boxes):
                        with Image.open(io.BytesIO(main_bytes)) as page_im:
                            main_bytes = _img_to_png_bytes(erase_strikes_on_page(page_im, boxes, strike_boxes))
                images_payload = [(main_bytes, "image/png")] + [(_img_to_png_bytes(im), "image/png") for im in cell_imgs]
                if args.zoom_long_cells:
                    for c_i, c_im in enumerate(cell_imgs):
                        exp_l = math.expm1(max(0.0, s2_traces[c_i].expected_log_chars)) if c_i < len(s2_traces) else None
                        if should_zoom_cell(c_im, exp_l, args.zoom_min_height, args.zoom_min_expected):
                            strips = crop_cell_zoom_tiles(c_im)
                            for s_idx, (s_im, _) in enumerate(strips, 1):
                                images_payload.append((_img_to_png_bytes(s_im), "image/png"))
                            zoom_notes.append(f"ô #{c_i + 1} ({len(strips)} dải phóng to)")
            if args.save_inputs:
                # Lưu đúng ảnh gửi Gemma (ô có khung đỏ, ô cuối kéo dài, tiles) để soi lại khi kết quả xấu đi; ảnh trang chỉ
                # lưu khi khác ảnh gốc của bộ dữ liệu (đã làm thẳng / vẽ SoM). Lời nhắc động nằm trong trace_v8.jsonl.
                in_dir = out_dir / "inputs" / sid
                in_dir.mkdir(parents=True, exist_ok=True)
                for i, (b, _) in enumerate(images_payload):
                    if i == 0 and margin_info.get("layout") in (None, "flex") and not args.use_som:
                        continue
                    with Image.open(io.BytesIO(b)) as im_in:
                        im_in.convert("RGB").save(in_dir / ("page.jpg" if i == 0 else f"c{i - 1}.jpg"), quality=85)
            timings["stage2b_ms"] = round((time.monotonic() - t) * 1000.0, 2)
            _say(sid, stage, f"strike_model={run_mode['strike_model']} "
                             f"boxes={[len(b) for b in strike_boxes]} margin_into={margin_into}")

            # --- STAGE 3: Pass-1 VLM ---
            stage = "stage3_vlm_pass1"
            base_prompt = rp5.make_prompt(kind, count, cfg, task_ctx.get("/".join(sid.split("_")[:2])))
            use_boxes = args.strike_mode != "off" and trusted
            strong = [i for i, b in enumerate(strike_boxes) if b and (args.strike_mode != "del" or strike_p[i] >= hi)]
            dyn_hint = (build_dynamic_page_hint(
                s2_traces, margin_info["has_margin_bottom_crop"] or margin_into is not None, crossout_threshold=hint_th,
                strike_cells=strong if use_boxes else None,
                weak_strike_cells=[i for i, b in enumerate(strike_boxes) if b and i not in strong] if use_boxes else None,
                plain_cells=[i for i, (b, p) in enumerate(zip(strike_boxes, strike_p))
                             if not b and p >= lo] if use_boxes else None,
                strike_mode=args.strike_mode, margin_extended_into=margin_into,
                include_length_hints=args.length_hints)
                        if cfg.get("enable_dynamic_cell_hints", True) else "")
            if zoom_notes:
                dyn_hint += (
                    "\n- Các ảnh bổ sung ở cuối là các dải ngang phóng to theo thứ tự từ trên xuống cho: "
                    + ", ".join(zoom_notes)
                    + ". Dùng chúng để đọc rõ chỉ số nhỏ, phân số và ma trận mà không bỏ sót dòng."
                )
            t = time.monotonic()
            payload = _build_payload(images_payload, "image/png", base_prompt + dyn_hint, cfg.get("thinking_level"),
                                     cfg["system_instruction"], cfg.get("temperature"), cfg.get("media_resolution"))
            raw_pass1, info1 = rp1026.resilient_send(client, payload, ns)
            loop_detected = False
            if not info1.get("error") and args.loop_fallback_temp > 0:
                had_loop, cleaned_loop, _ = detect_and_collapse_loop(raw_pass1)
                if had_loop:
                    loop_detected = True
                    retry_payload = _build_payload(
                        images_payload, "image/png", base_prompt + dyn_hint, cfg.get("thinking_level"),
                        cfg["system_instruction"], args.loop_fallback_temp, cfg.get("media_resolution"),
                    )
                    retry_raw, retry_info = rp1026.resilient_send(client, retry_payload, ns)
                    if not retry_info.get("error") and retry_raw:
                        raw_pass1, info1 = retry_raw, retry_info
                    _, raw_pass1, _ = detect_and_collapse_loop(raw_pass1)
            timings["stage3_pass1_ms"] = round((time.monotonic() - t) * 1000.0, 2)
            if info1.get("error"):
                raise RuntimeError(f"VLM pass1 lỗi: {info1.get('error')}")
            _say(sid, stage, f"images={len(images_payload)} out_chars={len(raw_pass1)} ms={timings['stage3_pass1_ms']}")

            stage = "stage3_parse"
            clean_p1 = rp1026.post_fix(rp5.postprocess(rp1026.pre_fix(raw_pass1), f"phieu_{kind}"), raw_pass1, f"phieu_{kind}")
            p1_cells, _ = split_answers(clean_p1)
            _, p1_markup = strip_markup(rp1026.pre_fix(raw_pass1))
            cell_dels = per_cell_deleted(raw_pass1, [h for h, _ in p1_cells])
            # Chỉ dùng tín hiệu ảnh từng ô khi các ô đầu ra khớp các ô ảnh (thừa "Câu ?:" lề dưới ở cuối thì vẫn khớp).
            aligned = trusted and len(p1_cells) >= len(s2_traces)
            page_flags: list[str] = [] if (aligned or not trusted) else ["stage2_cell_align_mismatch"]

            # --- STAGE 4: kiểm toán cấp ô + hỏi lại cùng VLM ---
            stage = "stage4_audit"
            s3_traces: list[Stage3Pass1Trace] = []
            s4_traces: list[Stage4AuditTrace] = []
            flagged: list[int] = []
            for c_i, (h_i, b_i) in enumerate(p1_cells):
                s2_i = s2_traces[c_i] if (aligned and c_i < len(s2_traces)) else Stage2FlagsTrace()
                n_ch = len(b_i.replace(" ", ""))
                latex_ok, dollar_ok = check_latex_syntax(b_i)
                s3_t = Stage3Pass1Trace(so_cau_raw=h_i, raw_body=b_i, clean_body=b_i,
                                        deleted_spans=cell_dels[c_i] if c_i < len(cell_dels) else [],
                                        obs_log_chars=round(math.log1p(n_ch), 3),
                                        length_flag=cell_length_flag(s2_i, n_ch, len_reg, len_model),
                                        latex_balanced=latex_ok, dollar_balanced=dollar_ok)
                s3_traces.append(s3_t)
                needs, reasons = audit_cell_for_reask(s2_i, s3_t, crossout_reask_threshold=reask_th)
                if needs and aligned and c_i < len(cell_pils):  # chỉ hỏi lại ô có ảnh crop tương ứng
                    flagged.append(c_i)
                s4_traces.append(Stage4AuditTrace(needs_reask=needs, trigger_reasons=reasons))
            merged = list(p1_cells)

            if cfg.get("enable_pass2_reask", True) and flagged:
                stage = "stage4_vlm_pass2"
                t = time.monotonic()
                montage = create_reask_montage(cell_pils, flagged)
                p2_payload = _build_payload([(_img_to_png_bytes(montage), "image/png")], "image/png", REASK_PROMPT,
                                            cfg.get("thinking_level"), cfg["system_instruction"], cfg.get("temperature"),
                                            cfg.get("media_resolution"))
                raw_pass2, info2 = rp1026.resilient_send(client, p2_payload, ns)
                timings["stage4_pass2_ms"] = round((time.monotonic() - t) * 1000.0, 2)
                if info2.get("error") or not raw_pass2.strip():
                    page_flags.append(f"pass2_failed:{info2.get('error') or 'empty'}")  # giữ Pass 1, không hỏng trang
                    for ci in flagged:
                        s4_traces[ci].decision_reason = "Pass 2 lỗi/rỗng → giữ Pass 1"
                else:
                    for ci, (p2_body, p2_del) in parse_pass2(raw_pass2, flagged).items():
                        ok, reason = accept_or_reject_pass2(s2_traces[ci], s3_traces[ci], p2_body, p2_del,
                                                            s4_traces[ci].trigger_reasons)
                        s4 = s4_traces[ci]
                        s4.pass2_raw_body = p2_body
                        s4.pass2_clean_body = p2_body
                        s4.pass2_deleted_spans = p2_del
                        s4.pass2_accepted = ok
                        s4.decision_reason = reason
                        if ok:
                            merged[ci] = (merged[ci][0], p2_body)
                    for ci in flagged:
                        if not s4_traces[ci].decision_reason:
                            s4_traces[ci].decision_reason = "Pass 2 không trả vùng này → giữ Pass 1"
            accepted = sum(s.pass2_accepted for s in s4_traces)
            _say(sid, "stage4", f"flagged={len(flagged)} accepted={accepted}")

            # --- STAGE 5: hậu xử lý tất định ---
            stage = "stage5_postprocess"
            t = time.monotonic()
            final_lines: list[str] = []
            cell_records: list[CellTraceRecord] = []
            for c_i, (h_i, b_i) in enumerate(merged):
                after, rules, rb, rb_reason = v3_canon_cell_with_trace(b_i, enable_wrap_math=True)
                final_lines.append(f"Câu {h_i}: {after}".rstrip())
                cell_records.append(CellTraceRecord(
                    cell_idx=c_i, so_cau_final=h_i,
                    stage1=s1_traces[c_i] if (aligned and c_i < len(s1_traces)) else Stage1CellTrace(),
                    stage2=s2_traces[c_i] if (aligned and c_i < len(s2_traces)) else Stage2FlagsTrace(),
                    stage3=s3_traces[c_i], stage4=s4_traces[c_i],
                    stage5=Stage5PostTrace(before_canon=b_i, after_canon=after, applied_rules=rules,
                                           rollback_triggered=rb, rollback_reason=rb_reason)))
            repaired = validate_structure("\n".join(final_lines), count)
            timings["stage5_post_ms"] = round((time.monotonic() - t) * 1000.0, 2)

            stage = "write_output"
            page_trace = PageTraceRecord(
                sample_id=sid, model=cfg["model"], loai_phieu=kind, timing_ms=timings, num_boxes_detected=len(crops),
                ink_outside_bottom=margin_info["ink_outside_bottom"],
                has_margin_bottom_crop=margin_info["has_margin_bottom_crop"], dynamic_hint_injected=dyn_hint,
                page_flags=page_flags + repaired.flags, cells=cell_records)
            all_deleted = list(p1_markup.get("deleted", [])) + [d for s in s4_traces if s.pass2_accepted
                                                               for d in s.pass2_deleted_spans]
            record = {
                "sample_id": sid, "model_name": cfg["model"], "variant": cfg.get("variant", "v8"),
                "prediction": repaired.text, "raw_prediction": raw_pass1,
                "structure_flags": page_flags + repaired.flags, "expected_cells": count,
                "removed_blocks": repaired.removed_blocks, "mode_used": "crops" if trusted else "tiles",
                "layout": margin_info["layout"],
                "phieu": kind, "reask_cells_triggered": flagged, "reask_cells_accepted": accepted,
                "markup": {**p1_markup, "deleted": all_deleted}, **info1,
                "strike_mode": args.strike_mode, "strike_boxes": [[b["bbox"] for b in bs] for bs in strike_boxes],
                "erase_page": bool(args.erase_page and any(strike_boxes)),
                "strike_model": run_mode["strike_model"],
                "strike_scores": [round(float(p), 4) for p in strike_p],
                "margin_extended_into": margin_into,
                "loop_detected": loop_detected,
                **({"length_anomalies": [
                    length_anomaly(len(b_i.replace(" ", "")), math.expm1(max(0.0, s2_traces[c_i].expected_log_chars)))
                    if (aligned and c_i < len(s2_traces)) else None
                    for c_i, (_, b_i) in enumerate(merged)
                ]} if args.length_hints else {}),
            }
            stage_row = {
                "sample_id": sid, "ok": True, "mode": record["mode_used"], "boxes": len(boxes), "cells_img": len(s2_traces),
                "cells_out": len(p1_cells), "aligned": aligned, "margin": margin_info["has_margin_bottom_crop"],
                "crossout_cells": n_cross, "reask": len(flagged), "reask_accepted": accepted,
                "canon_rules": sum(len(c.stage5.applied_rules) for c in cell_records),
                "rollbacks": sum(c.stage5.rollback_triggered for c in cell_records),
                "flags": page_flags + repaired.flags, **timings,
            }
            with write_lock:
                _append(preds_path, record)
                _append(trace_path, page_trace.to_dict())
                _append(stage_log_path, stage_row)
                progress[0] += 1
                summary["ok"] += 1
                summary["mode_" + record["mode_used"]] += 1
                summary["reask_cells"] += len(flagged)
                summary["reask_accepted"] += accepted
                summary["align_mismatch"] += int(not aligned and trusted)
                print(f"[{progress[0]}/{total_count}] {sid}: OK mode={record['mode_used']} cells={len(p1_cells)}"
                      f"/{len(s2_traces) or '-'} reask={len(flagged)}→{accepted} flags={stage_row['flags']}", flush=True)
            return True
        except Exception as exc:  # ghi rõ bước hỏng: xử lý ảnh / model DL / VLM / hậu xử lý; trang sẽ được chạy lại
            msg = f"{type(exc).__name__}: {exc}"
            err_rec = {"sample_id": sid, "model_name": cfg["model"], "variant": cfg.get("variant", "v8"),
                       "prediction": "", "phieu": kind, **{k: v for k, v in info1.items() if k != "error"},
                       "error": info1.get("error") or msg, "failed_stage": stage}
            with write_lock:
                _append(preds_path, err_rec)
                _append(errors_path, {"sample_id": sid, "failed_stage": stage, "error": msg,
                                      "traceback": traceback.format_exc(limit=6), "timing_ms": timings})
                _append(stage_log_path, {"sample_id": sid, "ok": False, "failed_stage": stage, "error": msg, **timings})
                summary["err"] += 1
                summary["err@" + stage] += 1
                print(f"[ERR] {sid} @ {stage}: {msg}", flush=True)
            return False

    num_workers = args.workers if args.workers > 0 else int(cfg.get("workers") or cfg.get("max_concurrency") or 16)
    t_run = time.monotonic()
    if num_workers <= 1:
        for sid in todo_ids:
            process_one_page(sid)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as ex:
            list(ex.map(process_one_page, todo_ids))

    final_ok = load_completed_ids(preds_path)
    run_summary = {
        "model": cfg["model"], "dataset": args.dataset, "pages_total": len(all_ids),
        "pages_ok_total": len(final_ok & set(all_ids)), "this_run": dict(summary),
        "errors_by_stage": {k[4:]: v for k, v in summary.items() if k.startswith("err@")},
        "wall_s": round(time.monotonic() - t_run, 1), "crossout_hint_th": hint_th, "crossout_reask_th": reask_th,
        "stage2": "dl_suite" if dl_suite else "logreg_v2",
    }
    (out_dir / "run_summary.json").write_text(json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[v8 Runner] TÓM TẮT: " + json.dumps(run_summary, ensure_ascii=False), flush=True)
    return 0 if summary["err"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
