"""Chạy kiểm toán & ghi log truy vết từng bước (Stage 1 -> Stage 5) cho từng mô hình đơn lẻ (Single-VLM v8).

Cho phép biết chính xác:
  1. Ở từng mô hình (gemini-3.1-flash-lite, gemini-3.5-flash-lite, gemma-4-31b-it), mỗi tầng xử lý
     giúp giảm bao nhiêu điểm CER trên dev và test.
  2. Có bao nhiêu ô được cứu (improved) vs bị hồi quy (regressed) bởi từng quy tắc trong Stage 5.
  3. Cổng kiểm toán Stage 4 (Self-Audit Gate) gắn cờ bao nhiêu % số ô cần hỏi lại (Pass-2 Re-ask)
     và bắt trúng bao nhiêu % số ô thực sự bị lỗi nặng (CER > 0.15 hoặc lọt gach_xoa).
  4. Toàn bộ các ô còn lỗi sau Stage 5 nằm ở nguyên nhân gốc rễ nào (9 nhóm Root Cause).

Chạy:
    python -X utf8 scripts/inspect_v8_trace.py
"""

from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_preds import align_physical
from scripts.score_run1453 import load_pages, norm_key, score
from src.cell_flags import length_flag, predict_logreg
from src.cell_flags_v2 import load_v2_models
from src.dl_models_v8 import load_v8_dl_suite
from src.pipeline_logger import (
    CellEvalAttribution,
    CellTraceRecord,
    PageTraceRecord,
    Stage1CellTrace,
    Stage2FlagsTrace,
    Stage3Pass1Trace,
    Stage4AuditTrace,
    Stage5PostTrace,
    TraceLogger,
    classify_remaining_error,
    map_cause_to_blame_group,
)
from src.metrics import normalize_text
from src.postprocess import postprocess as postprocess_v7, strip_markup
from src.postprocess_v8 import postprocess_v8_page
from src.reask_crop_v8 import audit_cell_for_reask, build_dynamic_page_hint, check_latex_syntax
from src.structure import split_answers


def cell_cer(gt_text: str, pred_text: str) -> float:
    """CER chuẩn hóa (verbatim trên normalize_text, giữ nguyên $ và LaTeX để đo chính xác tác động của Stage 5)."""
    kg = normalize_text(gt_text or "")
    kp = normalize_text(pred_text or "")
    if not kg and not kp:
        return 0.0
    if not kg:
        return 1.0
    return round(Levenshtein.distance(kg, kp) / max(len(kg), 1), 4)


def load_records(jsonl_path: Path) -> dict[str, dict]:
    out = {}
    if not jsonl_path.exists():
        return out
    for line in jsonl_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("error") or not isinstance(r.get("prediction"), str):
            continue
        out[r["sample_id"]] = r
    return out


def load_cached_dl_map() -> dict[str, tuple[np.ndarray, int, float, float]]:
    """Đọc cache đặc trưng 65 chiều (8.673 ô toàn gt_v3) từ results_cell_flags_20261024/v8_dl_features_cache.npz."""
    cache_path = ROOT / "results_cell_flags_20261024" / "v8_dl_features_cache.npz"
    if not cache_path.exists():
        return {}
    d = np.load(cache_path, allow_pickle=True)
    out = {}
    for cid, x65, ink_px, ink_r, span_r in zip(d["ids"], d["x65"], d["ink_px"], d["ink_ratio"], d["span_ratio"]):
        out[str(cid)] = (x65, int(ink_px), float(ink_r), float(span_r))
    return out


def trace_and_evaluate_single_model(
    model_tag: str,
    split_name: str,
    pred_path: Path,
    common_ids: list[str],
    pages: dict[str, dict],
    dl_feat_map: dict[str, tuple[np.ndarray, int, float, float]],
    dl_suite: tuple | None,
    out_dir: Path,
) -> dict:
    records = load_records(pred_path)
    ids = [s for s in common_ids if s in records]

    preds_stage3_v7: dict[str, str] = {}
    preds_stage5_v8: dict[str, str] = {}

    logger = TraceLogger(out_dir / f"trace_{model_tag}_{split_name}.jsonl")

    root_causes: collections.Counter = collections.Counter()
    rule_triggers: collections.Counter = collections.Counter()
    reask_reasons_counter: collections.Counter = collections.Counter()

    total_cells = 0
    flagged_reask_cells = 0
    true_hard_cells = 0
    flagged_and_hard = 0
    cells_improved_s5 = 0
    cells_regressed_s5 = 0
    regressed_examples: list[dict] = []

    for sid in ids:
        rec = records[sid]
        gt_page = pages[sid]
        loai_phieu = gt_page.get("loai_phieu", "A")
        content_type = f"phieu_{loai_phieu}"

        raw_pred = rec.get("raw_prediction") or rec["prediction"]
        # Stage 3: bản v7 chuẩn hiện tại
        stage3_page_text = rec["prediction"]
        preds_stage3_v7[sid] = stage3_page_text

        # Stage 5: bản hậu xử lý v8 (có trace từng ô)
        stage5_page_text, post_info = postprocess_v8_page(
            raw_pred,
            content_type=content_type,
            enable_wrap_math=True,
            base_v7_pred=stage3_page_text,
        )
        preds_stage5_v8[sid] = stage5_page_text

        s3_cells, _ = split_answers(stage3_page_text)
        s5_cells_info = post_info["cells_post"]
        page_del_spans = (post_info.get("markup") or {}).get("deleted") or []

        gt_cau = gt_page.get("cau") or []
        gt_heads = [str(c.get("so_cau") or "?") for c in gt_cau]
        pr_heads = [h for h, _ in s3_cells]
        pair_map = dict(align_physical(gt_heads, pr_heads))

        page_trace = PageTraceRecord(
            sample_id=sid,
            model=model_tag,
            split=split_name,
            loai_phieu=loai_phieu,
            num_boxes_detected=len(s3_cells),
        )

        s2_list_for_hint: list[Stage2FlagsTrace] = []

        for g_idx, g_cell in enumerate(gt_cau):
            total_cells += 1
            p_idx = pair_map.get(g_idx)
            s3_head, s3_body = s3_cells[p_idx] if (p_idx is not None and p_idx < len(s3_cells)) else ("?", "")
            s5_item = s5_cells_info[p_idx] if (p_idx is not None and p_idx < len(s5_cells_info)) else {
                "so_cau": s3_head,
                "before_canon": s3_body,
                "after_canon": s3_body,
                "applied_rules": [],
                "rollback_triggered": False,
                "rollback_reason": "",
            }

            # Tra đặc trưng Stage 2 từ bộ 4 mô hình DL/ML (v8_dl_suite.npz)
            cid = f"{sid}_c{g_idx}"
            s2_trace = Stage2FlagsTrace()
            l_flag = ""
            cross_th = 0.45
            n_clean_chars = len(norm_key(s3_body).replace(" ", ""))
            if cid in dl_feat_map and dl_suite is not None:
                strike_mlp, blank_mlp, qbox_mlp, len_reg = dl_suite
                cross_th = float(strike_mlp.threshold)
                x65, ink_px, ink_r, span_r = dl_feat_map[cid]
                prob_strike = float(strike_mlp.predict_proba(x65)[0])
                prob_blank = float(blank_mlp.predict_proba(x65)[0])
                exp_log, l_flag = (
                    len_reg.flag_cell(ink_px, ink_r, prob_strike, span_r, n_clean_chars)
                    if ink_px > 20
                    else (0.0, "")
                )
                cc_cnt = int(round(math.expm1(float(x65[25]))))
                s2_trace = Stage2FlagsTrace(
                    ink_ratio=round(ink_r, 5),
                    ink_pixels=ink_px,
                    crossout_prob=round(prob_strike, 4),
                    cc_strike_count=cc_cnt,
                    strike_span_width_ratio=round(span_r, 4),
                    double_line_strike=bool(x65[28] > 0.5),
                    expected_log_chars=round(exp_log, 3),
                    blank_candidate=bool(prob_blank >= blank_mlp.threshold or ink_px < 20),
                )
            s2_list_for_hint.append(s2_trace)

            latex_ok, dollar_ok = check_latex_syntax(s3_body)

            s3_trace = Stage3Pass1Trace(
                so_cau_raw=s3_head,
                raw_body=s3_body,
                clean_body=s3_body,
                deleted_spans=page_del_spans if g_idx == 0 else [],
                obs_log_chars=round(math.log1p(n_clean_chars), 3),
                length_flag=l_flag,
                latex_balanced=latex_ok,
                dollar_balanced=dollar_ok,
            )

            # Stage 4: Kiểm toán xem ô này có cần đưa vào Montage Re-ask không
            needs_reask, reasons = audit_cell_for_reask(s2_trace, s3_trace, crossout_reask_threshold=cross_th)
            for r_tag in reasons:
                reask_reasons_counter[r_tag] += 1

            s4_trace = Stage4AuditTrace(
                needs_reask=needs_reask,
                trigger_reasons=reasons,
                pass2_accepted=False,
                decision_reason="Offline trace mode (Pass 2 Montage triggered)" if needs_reask else "Pass 1 clean",
            )

            # Nếu BlankCell-MLP v2 dự báo ô trống với độ tin cậy 100% (p_blank >= 0.99) mà VLM bịa chữ -> xóa ảo giác!
            after_canon_val = s5_item["after_canon"]
            applied_rules_list = list(s5_item["applied_rules"])
            if s2_trace.blank_candidate and s2_trace.ink_pixels < 35 and after_canon_val.strip():
                after_canon_val = ""
                applied_rules_list.append("dl_blank_mlp_guard_cleared")
                if p_idx is not None and p_idx < len(s5_cells_info):
                    s5_cells_info[p_idx]["after_canon"] = ""

            s5_trace = Stage5PostTrace(
                before_canon=s5_item["before_canon"],
                after_canon=after_canon_val,
                applied_rules=applied_rules_list,
                rollback_triggered=s5_item["rollback_triggered"],
                rollback_reason=s5_item["rollback_reason"],
            )
            for r_name in applied_rules_list:
                rule_triggers[r_name.split("(")[0]] += 1

            # Đối chiếu với GT v3 để tính Attribution từng bước
            gt_nd = g_cell.get("noi_dung") or ""
            gt_gx = g_cell.get("gach_xoa") or []
            gt_vung = g_cell.get("vung", "trong_khung")
            gt_unsure = bool(g_cell.get("khong_chac")) or "[không đọc được]" in gt_nd

            cer3 = cell_cer(gt_nd, s3_body)
            cer5 = cell_cer(gt_nd, s5_trace.after_canon)
            delta5 = round(cer5 - cer3, 4)

            leaked = []
            for gx in gt_gx:
                gx_clean = (gx or "").strip()
                if len(norm_key(gx_clean)) >= 6 and norm_key(gx_clean) in norm_key(s5_trace.after_canon):
                    leaked.append(gx_clean)

            is_hard = (not gt_unsure) and (cer3 > 0.15 or bool(leaked))
            if needs_reask:
                flagged_reask_cells += 1
            if is_hard:
                true_hard_cells += 1
                if needs_reask:
                    flagged_and_hard += 1

            if not gt_unsure:
                if delta5 < -0.001:
                    cells_improved_s5 += 1
                elif delta5 > 0.001:
                    cells_regressed_s5 += 1
                    if len(regressed_examples) < 10:
                        regressed_examples.append(
                            {
                                "sample_id": sid,
                                "cell_idx": g_idx,
                                "so_cau": str(g_cell.get("so_cau") or "?"),
                                "cer_before": cer3,
                                "cer_after": cer5,
                                "rules": s5_trace.applied_rules,
                                "gt": gt_nd[:140],
                                "before": s3_body[:140],
                                "after": s5_trace.after_canon[:140],
                            }
                        )

            attr = CellEvalAttribution(
                gt_so_cau=str(g_cell.get("so_cau") or "?"),
                gt_noi_dung=gt_nd,
                gt_gach_xoa=gt_gx,
                gt_vung=gt_vung,
                gt_unsure=gt_unsure,
                cer_stage3=cer3,
                cer_stage4=cer3,
                cer_stage5=cer5,
                delta_cer_stage4=0.0,
                delta_cer_stage5=delta5,
                leaked_gach_xoa=leaked,
            )

            cell_rec = CellTraceRecord(
                cell_idx=g_idx,
                so_cau_final=s5_item["so_cau"],
                stage1=Stage1CellTrace(is_margin_overflow=(gt_vung == "ngoai_khung")),
                stage2=s2_trace,
                stage3=s3_trace,
                stage4=s4_trace,
                stage5=s5_trace,
                attribution=attr,
            )
            attr.remaining_error_root_cause = classify_remaining_error(cell_rec, attr)
            root_causes[attr.remaining_error_root_cause] += 1
            page_trace.cells.append(cell_rec)

        page_trace.dynamic_hint_injected = build_dynamic_page_hint(s2_list_for_hint, crossout_threshold=cross_th)
        logger.log_page(page_trace)

    trace_file = logger.flush()
    sc_s3 = score(pages, preds_stage3_v7, ids)
    sc_s5 = score(pages, preds_stage5_v8, ids)

    return {
        "model": model_tag,
        "split": split_name,
        "pages_evaluated": len(ids),
        "total_cells": total_cells,
        "trace_file": str(trace_file.relative_to(ROOT)),
        "metrics_stage3_v7": {
            k: round(sc_s3[k], 2) if isinstance(sc_s3.get(k), float) else sc_s3.get(k)
            for k in ("whole_page", "verbatim", "semantic", "cer_norm", "text_cer", "math_cer", "omitted", "extra")
        },
        "metrics_stage5_v8": {
            k: round(sc_s5[k], 2) if isinstance(sc_s5.get(k), float) else sc_s5.get(k)
            for k in ("whole_page", "verbatim", "semantic", "cer_norm", "text_cer", "math_cer", "omitted", "extra")
        },
        "stage4_gate_audit": {
            "flagged_reask_cells": flagged_reask_cells,
            "flagged_rate_pct": round(100.0 * flagged_reask_cells / max(total_cells, 1), 2),
            "true_hard_cells": true_hard_cells,
            "hard_cells_caught": flagged_and_hard,
        },
        "stage5_impact": {
            "cells_improved": cells_improved_s5,
            "cells_regressed": cells_regressed_s5,
            "net_cells_helped": cells_improved_s5 - cells_regressed_s5,
            "top_applied_rules": dict(rule_triggers.most_common(10)),
            "sample_regressions": regressed_examples[:5],
        },
        "stage4_reask_triggers": dict(reask_reasons_counter.most_common()),
        "remaining_error_root_causes": dict(root_causes.most_common()),
    }


def _last_by_sid(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("sample_id"):
                    out[r["sample_id"]] = r
    return out


def _page_text(cells: list[tuple[str, str]]) -> str:
    return "\n".join(f"Câu {h}: {b}".rstrip() for h, b in cells)


def leaked_struck(gt_nd: str, gach_xoa: list[str], pred: str) -> list[str]:
    """Cụm gạch xóa trong nhãn bị chép vào dự đoán: khớp mờ (cùng cách CER chính) và bỏ đoạn khớp đi thì CER
    giảm. Bản cũ đòi trùng nguyên văn sau norm_key nên lọt mất khi model đổi khoảng trắng/LaTeX
    (vd lop05_bai02_0047 ô 2 chép nguyên dòng gạch mà vẫn ghi lọt=[]). Điều kiện "CER giảm" tránh đếm oan
    khi học sinh gạch rồi viết lại gần y hệt."""
    gk, pk = norm_key(gt_nd), norm_key(pred)
    best = Levenshtein.distance(gk, pk)
    out = []
    for x in gach_xoa:
        xk = norm_key(x or "")
        if len(xk) < 6 or "không đọc được" in (x or ""):
            continue
        a = fuzz.partial_ratio_alignment(xk, pk, score_cutoff=70)
        if not a:
            continue
        cand = pk[:a.dest_start] + pk[a.dest_end:]
        d = Levenshtein.distance(gk, cand)
        if d < best:
            out.append(x.strip())
            pk, best = cand, d
    return out


def audit_live_run(run_dirs: list[Path], model_tag: str, splits: list[str], out_dir: Path) -> list[dict]:
    """Kiểm toán kết quả v8 LIVE (đọc trace_v8.jsonl do run_pipeline_v8.py ghi, KHÔNG chạy lại gì).

    Với mỗi ô có nhãn gt_v3: CER sau Stage 3 (Pass 1), Stage 4 (sau hỏi lại) và Stage 5 (sau chuẩn hóa), ô được
    cứu / bị làm hỏng ở từng bước, nguyên nhân gốc rễ và NHÓM BƯỚC CHỊU TRÁCH NHIỆM (xử lý ảnh Stage 1 · model DL/ML
    Stage 2 · VLM Stage 3–4 · hậu xử lý Stage 5). Trang lỗi lấy từ errors.jsonl theo failed_stage."""
    traces: dict[str, dict] = {}
    errors: dict[str, dict] = {}
    for d in run_dirs:
        traces.update(_last_by_sid(d / "trace_v8.jsonl"))
        errors.update(_last_by_sid(d / "errors.jsonl"))
    ok_ids = set(traces)
    errors = {s: e for s, e in errors.items() if s not in ok_ids}  # trang lỗi rồi chạy lại thành công thì bỏ
    splits_map = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for split_name in splits:
        split_ids = set(splits_map[split_name]) if split_name != "all" else {s for v in splits_map.values() for s in v}
        ids = sorted(ok_ids & split_ids)
        pages = load_pages(ROOT / "data/gt_v3/final", ids=set(ids))
        ids = [s for s in ids if s in pages]
        preds: dict[int, dict[str, str]] = {3: {}, 4: {}, 5: {}}
        rc_counter: collections.Counter = collections.Counter()
        blame: collections.Counter = collections.Counter()
        trig: collections.Counter = collections.Counter()
        cnt: collections.Counter = collections.Counter()
        examples: dict[str, list] = collections.defaultdict(list)
        logger = TraceLogger(out_dir / f"trace_{model_tag}_{split_name}.jsonl")
        for sid in ids:
            tr = traces[sid]
            cells = tr.get("cells") or []
            c3 = [(c["so_cau_final"], c["stage3"]["clean_body"]) for c in cells]
            c4 = [(c["so_cau_final"], c["stage4"]["pass2_clean_body"] if c["stage4"]["pass2_accepted"]
                   else c["stage3"]["clean_body"]) for c in cells]
            c5 = [(c["so_cau_final"], c["stage5"]["after_canon"]) for c in cells]
            preds[3][sid], preds[4][sid], preds[5][sid] = _page_text(c3), _page_text(c4), _page_text(c5)

            gt_cau = pages[sid].get("cau") or []
            pair = dict(align_physical([str(g.get("so_cau") or "?") for g in gt_cau], [h for h, _ in c5]))
            page_rec = PageTraceRecord(sample_id=sid, model=model_tag, split=split_name,
                                       loai_phieu=tr.get("loai_phieu", ""), timing_ms=tr.get("timing_ms", {}),
                                       num_boxes_detected=tr.get("num_boxes_detected", 0),
                                       has_margin_bottom_crop=tr.get("has_margin_bottom_crop", False),
                                       page_flags=tr.get("page_flags", []))
            for g_idx, g in enumerate(gt_cau):
                p_idx = pair.get(g_idx)
                raw = cells[p_idx] if (p_idx is not None and p_idx < len(cells)) else None
                rec = CellTraceRecord(
                    cell_idx=g_idx, so_cau_final=raw["so_cau_final"] if raw else "?",
                    stage1=Stage1CellTrace(**{**raw["stage1"], "bbox": None}) if raw else Stage1CellTrace(),
                    stage2=Stage2FlagsTrace(**raw["stage2"]) if raw else Stage2FlagsTrace(),
                    stage3=Stage3Pass1Trace(**raw["stage3"]) if raw else Stage3Pass1Trace(),
                    stage4=Stage4AuditTrace(**raw["stage4"]) if raw else Stage4AuditTrace(),
                    stage5=Stage5PostTrace(**raw["stage5"]) if raw else Stage5PostTrace())
                gt_nd = g.get("noi_dung") or ""
                gt_unsure = bool(g.get("khong_chac")) or "[không đọc được]" in gt_nd
                b3 = rec.stage3.clean_body
                b4 = rec.stage4.pass2_clean_body if rec.stage4.pass2_accepted else b3
                b5 = rec.stage5.after_canon
                cer3, cer4, cer5 = cell_cer(gt_nd, b3), cell_cer(gt_nd, b4), cell_cer(gt_nd, b5)
                leaked = leaked_struck(gt_nd, g.get("gach_xoa") or [], b5)
                attr = CellEvalAttribution(
                    gt_so_cau=str(g.get("so_cau") or "?"), gt_noi_dung=gt_nd, gt_gach_xoa=g.get("gach_xoa") or [],
                    gt_vung=g.get("vung", "trong_khung"), gt_unsure=gt_unsure, cer_stage3=cer3, cer_stage4=cer4,
                    cer_stage5=cer5, delta_cer_stage4=round(cer4 - cer3, 4), delta_cer_stage5=round(cer5 - cer4, 4),
                    leaked_gach_xoa=leaked)
                attr.remaining_error_root_cause = classify_remaining_error(rec, attr)
                if (attr.remaining_error_root_cause == "STAGE1_MARGIN_OMITTED" and len(norm_key(gt_nd)) >= 2
                        and fuzz.partial_ratio(norm_key(gt_nd), norm_key(preds[5][sid])) >= 80):
                    # Chữ lề dưới CÓ trong trang, chỉ bị model nối vào cuối ô phía trên → CER cả trang gần như không đổi.
                    attr.remaining_error_root_cause = "STAGE1_MARGIN_MERGED"
                attr.blame_group = map_cause_to_blame_group(attr.remaining_error_root_cause)
                rec.attribution = attr
                page_rec.cells.append(rec)
                rc_counter[attr.remaining_error_root_cause] += 1
                blame[attr.blame_group] += 1
                cnt["cells"] += 1
                for r_tag in rec.stage4.trigger_reasons:
                    trig[r_tag] += 1
                cnt["reask_flagged"] += int(rec.stage4.needs_reask)
                cnt["reask_accepted"] += int(rec.stage4.pass2_accepted)
                if not gt_unsure:
                    for st, dlt in (("stage4", attr.delta_cer_stage4), ("stage5", attr.delta_cer_stage5)):
                        if dlt < -0.001:
                            cnt[f"{st}_improved"] += 1
                        elif dlt > 0.001:
                            cnt[f"{st}_regressed"] += 1
                            if len(examples[st]) < 8:
                                examples[st].append({"sample_id": sid, "cell_idx": g_idx, "gt": gt_nd[:140],
                                                     "before": (b3 if st == "stage4" else b4)[:140],
                                                     "after": (b4 if st == "stage4" else b5)[:140],
                                                     "reason": rec.stage4.decision_reason if st == "stage4"
                                                     else rec.stage5.applied_rules})
                if attr.blame_group.startswith("DO_") and len(examples[attr.blame_group]) < 8:
                    examples[attr.blame_group].append({"sample_id": sid, "cell_idx": g_idx,
                                                       "cause": attr.remaining_error_root_cause, "cer": cer5,
                                                       "gt": gt_nd[:120], "pred": b5[:120]})
            logger.log_page(page_rec)
        trace_file = logger.flush()
        keys = ("whole_page", "verbatim", "semantic", "cer_norm", "text_cer", "math_cer", "omitted", "extra")
        m = {st: score(pages, preds[st], ids) for st in (3, 4, 5)}

        def pick(sc: dict) -> dict:
            return {k: round(sc[k], 2) if isinstance(sc.get(k), float) else sc.get(k) for k in keys}

        split_err = {s: e for s, e in errors.items() if s in split_ids}
        rep = {
            "model": model_tag, "split": split_name, "pages_evaluated": len(ids), "total_cells": cnt["cells"],
            "pages_failed": len(split_err),
            "pages_failed_by_stage": dict(collections.Counter(e.get("failed_stage", "?") for e in split_err.values())),
            "trace_file": str(trace_file),
            "metrics_stage3_v7": pick(m[3]), "metrics_stage4": pick(m[4]), "metrics_stage5_v8": pick(m[5]),
            "stage4_gate_audit": {"flagged_reask_cells": cnt["reask_flagged"], "accepted": cnt["reask_accepted"],
                                  "flagged_rate_pct": round(100.0 * cnt["reask_flagged"] / max(cnt["cells"], 1), 2),
                                  "cells_improved": cnt["stage4_improved"], "cells_regressed": cnt["stage4_regressed"]},
            "stage5_impact": {"cells_improved": cnt["stage5_improved"], "cells_regressed": cnt["stage5_regressed"],
                              "net_cells_helped": cnt["stage5_improved"] - cnt["stage5_regressed"],
                              "sample_regressions": examples["stage5"][:5]},
            "stage4_reask_triggers": dict(trig.most_common()),
            "stage4_sample_regressions": examples["stage4"][:5],
            "remaining_error_root_causes": dict(rc_counter.most_common()),
            "blame_groups": dict(blame.most_common()),
            "blame_examples": {k: v for k, v in examples.items() if k.startswith("DO_")},
        }
        reports.append(rep)
        print(f"\n=== {model_tag} | {split_name.upper()} | {len(ids)} trang chấm, {len(split_err)} trang lỗi "
              f"{rep['pages_failed_by_stage']} ===")
        if ids:
            for st, name in ((3, "Stage3 Pass1"), (4, "Stage4 hỏi lại"), (5, "Stage5 chuẩn hóa")):
                mm = pick(m[st])
                print(f"  {name:<16} whole_page={mm['whole_page']}  cer_norm={mm['cer_norm']}  semantic={mm['semantic']}"
                      f"  text={mm['text_cer']}  math={mm['math_cer']}  omitted={mm['omitted']}")
        print(f"  Stage4: gắn cờ {cnt['reask_flagged']}/{cnt['cells']} ô, nhận {cnt['reask_accepted']}; "
              f"cứu {cnt['stage4_improved']} / làm hỏng {cnt['stage4_regressed']} ô. Lý do: {dict(trig.most_common())}")
        print(f"  Stage5: cứu {cnt['stage5_improved']} / làm hỏng {cnt['stage5_regressed']} ô")
        print(f"  Lỗi còn lại theo BƯỚC: {dict(blame.most_common())}")
        print(f"  Nguyên nhân chi tiết: {dict(rc_counter.most_common())}")
    (out_dir / "stage_attribution_report.json").write_text(json.dumps(reports, indent=2, ensure_ascii=False),
                                                           encoding="utf-8")
    print(f"\nĐã ghi {out_dir / 'stage_attribution_report.json'}")
    return reports


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", help="Thư mục kết quả v8 live (lặp được). Bỏ trống = chế độ offline cũ trên v7")
    ap.add_argument("--model-tag", default="gemma-4-31b-lora")
    ap.add_argument("--splits", default="test,dev")
    ap.add_argument("--out-dir", default="results_v8_trace")
    args = ap.parse_args()
    if args.run:
        audit_live_run([ROOT / r for r in args.run], args.model_tag, args.splits.split(","), ROOT / args.out_dir)
        return
    dl_npz = ROOT / "src/v8_dl_suite.npz"
    dl_suite = load_v8_dl_suite(dl_npz) if dl_npz.exists() else None
    dl_feat_map = load_cached_dl_map()
    splits_map = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
    out_dir = ROOT / "results_v8_trace"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_reports = []
    for split_name, lora_folder in [
        ("dev", "results_1026_vllm/gemma-4-31b-it-r16a32_lr1e-4_e2_lang_fp8_soft1120_dev"),
        ("test", "results_1026_vllm/gemma-4-31b-it-r16a32_lr1e-4_e2_lang_fp8_soft1120_test"),
    ]:
        split_ids = splits_map[split_name]
        p_31 = ROOT / "results_1026_v7/gemini-3.1-flash-lite/predictions.jsonl"
        p_35 = ROOT / "results_1026_v7/gemini-3.5-flash-lite/predictions.jsonl"
        p_lora = ROOT / lora_folder / "predictions.jsonl"

        r31 = load_records(p_31)
        r35 = load_records(p_35)
        rlora = load_records(p_lora)
        common_ids = sorted(set(split_ids) & set(r31) & set(r35) & set(rlora))
        pages = load_pages(ROOT / "data/gt_v3/final", ids=common_ids)

        print(f"\n==================== SPLIT: {split_name.upper()} (N={len(common_ids)} pages) ====================")
        for m_tag, p_path in [
            ("gemini-3.1-flash-lite", p_31),
            ("gemini-3.5-flash-lite", p_35),
            ("gemma-4-31b-lora", p_lora),
        ]:
            rep = trace_and_evaluate_single_model(
                m_tag,
                split_name,
                p_path,
                common_ids,
                pages,
                dl_feat_map,
                dl_suite,
                out_dir,
            )
            all_reports.append(rep)
            m3 = rep["metrics_stage3_v7"]
            m5 = rep["metrics_stage5_v8"]
            s5 = rep["stage5_impact"]
            s4 = rep["stage4_gate_audit"]
            print(
                f"[{m_tag}] whole_page: {m3['whole_page']:.2f}% -> {m5['whole_page']:.2f}% | "
                f"verbatim: {m3['verbatim']:.2f}% -> {m5['verbatim']:.2f}% | "
                f"text_cer: {m3['text_cer']:.2f}% -> {m5['text_cer']:.2f}% | "
                f"math_cer: {m3['math_cer']:.2f}% -> {m5['math_cer']:.2f}%"
            )
            print(
                f"   Stage 5 Cells: +{s5['cells_improved']} improved / -{s5['cells_regressed']} regressed "
                f"(Net: {s5['net_cells_helped']:+d} cells) | "
                f"Stage 4 Re-ask Gate flagged: {s4['flagged_reask_cells']}/{rep['total_cells']} cells ({s4['flagged_rate_pct']}%)"
            )
            print(f"   Remaining Error Root Causes: {rep['remaining_error_root_causes']}")

    summary_path = out_dir / "stage_attribution_report.json"
    summary_path.write_text(json.dumps(all_reports, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full stage attribution report to: {summary_path}")


if __name__ == "__main__":
    main()

