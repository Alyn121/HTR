"""Hệ thống ghi log truy vết từng bước (Step-by-Step Traceability & Error Attribution) cho Pipeline v8.

Mỗi trang và mỗi ô trả lời đều lưu vết qua 5 Stage:
  - Stage 1: Tách ô khung bảng, phát hiện mực tràn lề dưới (margin_bottom), đọc số câu Phiếu B (qbox).
  - Stage 2: Trích đặc trưng hình thái học & thành phần liên thông bị gạch cắt ngang (cell_flags_v2).
  - Stage 3: Đầu ra thô của VLM ở Lượt 1 (Pass-1 Single-VLM) + kiểm tra độ dài và thẻ <del>.
  - Stage 4: Cổng kiểm toán cấp ô (Self-Audit Gate) & kết quả hỏi lại vùng phóng đại (Pass-2 Montage Re-ask).
  - Stage 5: Hậu xử lý tất định chuẩn gt_v3 (postprocess_v8: canon_math + wrap_math + rollback guard).

Khi chạy kèm nhãn chuẩn (dev/test), module tự động tính độ giảm CER ở từng Stage (delta_cer_stage4,
delta_cer_stage5) và phân loại nguyên nhân gốc rễ (remaining_error_root_cause) cho mọi ô còn lỗi.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Stage1CellTrace:
    bbox: tuple[int, int, int, int] | None = None
    is_margin_overflow: bool = False
    qbox_pred: str = ""
    qbox_conf: float = 0.0


@dataclass
class Stage2FlagsTrace:
    ink_ratio: float = 0.0
    ink_pixels: int = 0
    crossout_prob: float = 0.0
    cc_strike_count: int = 0
    strike_span_width_ratio: float = 0.0
    double_line_strike: bool = False
    expected_log_chars: float = 0.0
    blank_candidate: bool = False


@dataclass
class Stage3Pass1Trace:
    so_cau_raw: str = ""
    raw_body: str = ""
    clean_body: str = ""
    deleted_spans: list[str] = field(default_factory=list)
    obs_log_chars: float = 0.0
    length_flag: str = ""  # "", "ngan", "dai"
    latex_balanced: bool = True
    dollar_balanced: bool = True


@dataclass
class Stage4AuditTrace:
    needs_reask: bool = False
    trigger_reasons: list[str] = field(default_factory=list)
    pass2_raw_body: str = ""
    pass2_clean_body: str = ""
    pass2_deleted_spans: list[str] = field(default_factory=list)
    pass2_accepted: bool = False
    decision_reason: str = ""


@dataclass
class Stage5PostTrace:
    before_canon: str = ""
    after_canon: str = ""
    applied_rules: list[str] = field(default_factory=list)
    rollback_triggered: bool = False
    rollback_reason: str = ""


@dataclass
class CellEvalAttribution:
    gt_so_cau: str = ""
    gt_noi_dung: str = ""
    gt_gach_xoa: list[str] = field(default_factory=list)
    gt_vung: str = "trong_khung"
    gt_unsure: bool = False
    cer_stage3: float = 0.0
    cer_stage4: float = 0.0
    cer_stage5: float = 0.0
    delta_cer_stage4: float = 0.0
    delta_cer_stage5: float = 0.0
    leaked_gach_xoa: list[str] = field(default_factory=list)
    remaining_error_root_cause: str = "NONE"
    blame_group: str = "OK_CHINH_XAC"


@dataclass
class CellTraceRecord:
    cell_idx: int
    so_cau_final: str
    stage1: Stage1CellTrace = field(default_factory=Stage1CellTrace)
    stage2: Stage2FlagsTrace = field(default_factory=Stage2FlagsTrace)
    stage3: Stage3Pass1Trace = field(default_factory=Stage3Pass1Trace)
    stage4: Stage4AuditTrace = field(default_factory=Stage4AuditTrace)
    stage5: Stage5PostTrace = field(default_factory=Stage5PostTrace)
    attribution: CellEvalAttribution | None = None


@dataclass
class PageTraceRecord:
    sample_id: str
    model: str
    split: str = ""
    loai_phieu: str = ""
    timing_ms: dict[str, float] = field(default_factory=dict)
    num_boxes_detected: int = 0
    ink_outside_bottom: float = 0.0
    has_margin_bottom_crop: bool = False
    dynamic_hint_injected: str = ""
    page_flags: list[str] = field(default_factory=list)
    cells: list[CellTraceRecord] = field(default_factory=list)
    page_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json_line(self) -> str:
        return json.dumps(dataclasses.asdict(self), ensure_ascii=False)


def map_cause_to_blame_group(root_cause: str) -> str:
    """Quy kết nguyên nhân gốc rễ (Root Cause) về đúng 1 trong 4 thành phần của Pipeline:
      - DO_XU_LY_ANH_STAGE1: Lỗi do bước xử lý ảnh (cắt khung, tràn lề dưới, khoanh QBox Phiếu B)
      - DO_MODEL_DL_ML_STAGE2: Lỗi do 4 model DL/ML phụ trợ (Strikethrough-ConvMLP bỏ sót gạch mờ, Blank-MLP, Length-ML)
      - DO_MODEL_VLM_STAGE3_4: Lỗi do model VLM chính (đọc nhầm chữ viết tay, sai cấu trúc LaTeX, giữ chữ gạch xóa, hỏi lại sai)
      - DO_HAU_XU_LY_STAGE5: Lỗi do bộ quy tắc chuẩn hóa hậu xử lý tất định Stage 5
    """
    if root_cause == "NONE":
        return "OK_CHINH_XAC"
    if root_cause == "GT_UNSURE_SKIPPED":
        return "GT_KHONG_CHAC_BO_QUA"
    if root_cause == "STAGE1_MARGIN_MERGED":
        return "LECH_O_KHONG_MAT_CHU"
    if root_cause in ("STAGE1_MARGIN_OMITTED", "STAGE1_QBOX_MISMATCH"):
        return "DO_XU_LY_ANH_STAGE1"
    if root_cause in ("STAGE2_CROSSOUT_FN",):
        return "DO_MODEL_DL_ML_STAGE2"
    if root_cause in ("STAGE5_CANON_REGRESSION",):
        return "DO_HAU_XU_LY_STAGE5"
    return "DO_MODEL_VLM_STAGE3_4"


def classify_remaining_error(
    cell: CellTraceRecord,
    attr: CellEvalAttribution,
    cer_threshold: float = 0.05,
) -> str:
    """Gán đúng 1 mã nguyên nhân gốc rễ (Root Cause Tag) cho mỗi ô còn lỗi (cer_stage5 > cer_threshold)."""
    # Chép chữ gạch xóa xét TRƯỚC nhãn không chắc: lỗi này quy được cho model dù nhãn có đoạn không chắc
    # (bản cũ dồn hết vào GT_UNSURE_SKIPPED, che mất lỗi gạch xóa).
    if attr.leaked_gach_xoa and attr.cer_stage5 > cer_threshold:
        return "STAGE2_CROSSOUT_FN" if cell.stage2.crossout_prob < 0.5 else "STAGE3_4_VLM_DEL_STUBBORN"
    if attr.gt_unsure:
        return "GT_UNSURE_SKIPPED"
    if attr.cer_stage5 <= cer_threshold and cell.so_cau_final == attr.gt_so_cau:
        return "NONE"

    # 1. Lỗi hồi quy ở Stage 5 (Post-processing làm tăng CER)
    if attr.delta_cer_stage5 > 0.01:
        return "STAGE5_CANON_REGRESSION"

    # 2. Lỗi hồi quy ở Stage 4 (Pass-2 Re-ask làm tăng CER)
    if attr.delta_cer_stage4 > 0.01:
        return "STAGE4_REASK_FALSE_ALARM"

    # 3. Sót hoàn toàn ô trả lời
    pred_clean = (cell.stage5.after_canon or "").strip()
    gt_clean = (attr.gt_noi_dung or "").strip()
    if gt_clean and not pred_clean:
        if attr.gt_vung == "ngoai_khung":
            return "STAGE1_MARGIN_OMITTED"
        return "STAGE3_CELL_OMITTED"

    # 4. Ô trống trong GT nhưng VLM chép chữ vào (thường là chữ gạch xóa cả ô hoặc ảo giác)
    if not gt_clean and pred_clean:
        if attr.gt_gach_xoa:
            if cell.stage2.crossout_prob < 0.5:
                return "STAGE2_CROSSOUT_FN"
            return "STAGE3_4_VLM_DEL_STUBBORN"
        return "STAGE3_BLANK_HALLUCINATION"

    # 5. Có rò rỉ chữ gạch xóa (gach_xoa trong GT xuất hiện nguyên khối trong dự đoán cuối)
    if attr.leaked_gach_xoa:
        if cell.stage2.crossout_prob < 0.5:
            return "STAGE2_CROSSOUT_FN"
        return "STAGE3_4_VLM_DEL_STUBBORN"

    # 6. Sai số thứ tự câu hỏi (đặc biệt trên Phiếu B) trong khi nội dung khá khớp
    if cell.so_cau_final != attr.gt_so_cau and attr.cer_stage5 <= 0.12:
        return "STAGE1_QBOX_MISMATCH"

    # 7. Lặp chuỗi / ảo giác độ dài
    if len(pred_clean) > max(int(1.8 * len(gt_clean)), len(gt_clean) + 60):
        return "STAGE3_VLM_HALLUCINATION_REPEAT"

    # 8. Sót nửa câu / sót dòng (ngắn bất thường so với GT)
    if len(pred_clean) < 0.55 * len(gt_clean) and len(gt_clean) >= 25:
        if attr.gt_vung == "ngoai_khung":
            return "STAGE1_MARGIN_OMITTED"
        return "STAGE3_VLM_LINE_TRUNCATION"

    # 9. Phân biệt lỗi cấu trúc Toán (LaTeX / $) vs lỗi đọc nhầm nét chữ viết tay
    if "$" in gt_clean or "\\" in gt_clean:
        # Nếu số cặp $ lệch hoặc có lệnh LaTeX phức tạp
        if pred_clean.count("$") != gt_clean.count("$") or "\\frac" in gt_clean or "\\begin" in gt_clean:
            return "STAGE3_VLM_MATH_STRUCTURE"

    return "STAGE3_VLM_HANDWRITING_SUB"


class TraceLogger:
    """Quản lý ghi file trace_v8.jsonl và tổng hợp thống kê từng bước."""

    def __init__(self, out_path: str | Path):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[PageTraceRecord] = []

    def log_page(self, record: PageTraceRecord) -> None:
        self.records.append(record)

    def flush(self) -> Path:
        with self.out_path.open("w", encoding="utf-8") as f:
            for r in self.records:
                f.write(r.to_json_line() + "\n")
        return self.out_path

