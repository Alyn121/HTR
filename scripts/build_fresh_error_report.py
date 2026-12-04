"""Readable error taxonomy for a fixed completed v5 evaluation snapshot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def table(frame):
    def cell(v):
        return str(v).replace("|", "\\|").replace("\n", "<br>")
    rows = ["| " + " | ".join(map(cell, frame.columns)) + " |",
            "| " + " | ".join("---" for _ in frame.columns) + " |"]
    rows += ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results_baigiai_v5_full")
    ap.add_argument("--report", default="fresh-errors-analysis.md")
    args = ap.parse_args()
    folder = ROOT / args.run
    report = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
    cells = pd.read_csv(folder / "cells.csv", keep_default_na=False)
    if set(cells.sample_id) != set(report["evaluated_ids"]):
        raise ValueError("Evaluation/cell snapshots differ; rerun evaluator")
    categories = pd.read_csv(folder / "error_categories.csv")
    slices = pd.read_csv(folder / "error_slices.csv")
    category_names = {"content_error": "Có edit nội dung", "wrong_question_number": "Sai số câu",
                      "blank_filled": "Nhãn nội dung trống nhưng model chép chữ",
                      "content_omitted": "Nhãn có nội dung nhưng model bỏ trống",
                      "missing": "Ô thiếu khi căn chỉnh", "extra": "Ô thừa khi căn chỉnh",
                      "tex_spacing_only_review": "Chỉ khác khoảng trắng sau lệnh TeX",
                      "uncertain_label": "Ngữ cảnh: nhãn không chắc",
                      "contains_math": "Ngữ cảnh: có công thức",
                      "crossout_present_in_label": "Ngữ cảnh: annotation có gạch xóa"}
    categories["category"] = categories.category.map(lambda k: category_names.get(k, k))
    clean = cells[(cells.kind == "matched") & ~cells["flags"].str.contains("uncertain_label")]
    edit_columns = [c for c in cells if c.startswith("edit_")]
    edit_counts = pd.DataFrame([{"Nhóm edit": c.removeprefix("edit_"), "Ký tự": int(pd.to_numeric(clean[c], errors="coerce").fillna(0).sum())} for c in edit_columns])
    # Keep all rows in CSV/gallery; rank examples for a readable overview.
    hardest = clean[clean.dist > 0].sort_values("dist", ascending=False).head(25).copy()
    hardest["Ảnh / ô"] = [f"[{r.sample_id} / {int(float(r.cell)) + 1}](../../../results_baigiai_v5_full/review/pages/{r.sample_id}.html)" for r in hardest.itertuples()]
    hardest = hardest.rename(columns={"gt": "Nhãn", "pred": "Dự đoán", "dist": "Edit", "flags": "Cờ"})
    findings_path = folder / "review/visual_findings.json"
    findings = json.loads(findings_path.read_text(encoding="utf-8"))["findings"] if findings_path.exists() else []
    parts = ["# Phân tích lỗi của lượt inference v5\n\n",
             f"Snapshot evaluator: **{report['successful_pages']}/721 ảnh thành công**, {report['failed_pages']} ảnh còn lỗi, {report['not_recorded']} ảnh chưa có bản ghi tại thời điểm chấm. Nguồn: `results_baigiai_v5_full/evaluation.json`; ID và hash mã chấm được lưu trong file đó.\n\n",
             "**Phạm vi kết luận**\n\nPhân loại tự động trên toàn bộ ô của các ảnh thành công trong snapshot. Có thể có thêm kết quả API đến sau thời điểm chấm. Chưa rà ảnh bằng mắt toàn bộ 721 trang. Nhãn không chắc và cờ ngữ cảnh được báo riêng; không tự động coi mọi sai khác là lỗi đọc của model.\n\n",
             "**Nhóm lỗi và thuộc tính ngữ cảnh**\n\n",
             table(categories.rename(columns={"category": "Nhóm", "cells": "Ô"})),
             "\n\nCác nhóm có thể chồng lấn. `blank_filled` còn có thể là chép phần đã gạch, không nhất thiết ảnh không có mực. Missing/extra được tính qua căn chỉnh với nhãn; ngoài ra runner có số crop và cờ cấu trúc độc lập để đối chiếu.\n\n",
             "**Ký tự edit trên ô ghép được, nhãn chắc**\n\n", table(edit_counts),
             "\n\nCác loại ký tự (dấu, số, toán, chữ khác, dấu câu/khoảng trắng) phân rã cùng tổng edit. Insert/delete/replace là một cách phân rã khác; không cộng hai nhóm với nhau. Đây là phân loại chuỗi, chưa khẳng định nguyên nhân thị giác.\n\n",
             "**Lát cắt độ khó**\n\n", table(slices.round(3)),
             "\n\nCác lát cắt là tương quan, không phải thí nghiệm quy nguyên nhân cho gạch xóa hay công thức. Bảng có cả nhãn không chắc; đối chiếu thêm hàng unsure=False và báo cáo ablation. CER sạch chỉ gồm ô ghép được, vì vậy đọc cùng chỉ số gồm cấu trúc.\n\n",
             "**Đối chiếu với baseline trên cùng ảnh**\n\n"]
    rows = []
    for comp in report["comparisons"]:
        a, b = comp["before"], comp["after"]
        rows.append({"Baseline": comp["baseline"], "Ảnh": comp["pages"],
                     "CER tổng trước → v5": f"{a['cer_all_cells']:.3f}% → {b['cer_all_cells']:.3f}%",
                     "CER chắc gồm cấu trúc trước → v5": f"{a['cer_certain_including_structure']:.3f}% → {b['cer_certain_including_structure']:.3f}%",
                     "CI95 delta tổng (điểm %)": str([round(v, 3) for v in comp["cer_all_delta_95ci_percentage_points"]])})
    parts += [table(pd.DataFrame(rows)), "\n\n**Ca đã đối chiếu ảnh bằng trợ lý**\n\n"]
    for r in findings:
        parts.append(f"- [{r['sample_id']}](../../../results_baigiai_v5_full/review/pages/{r['sample_id']}.html), phạm vi `{r['scope']}`: {r['finding']}\n")
    parts += ["\nĐây chưa phải gán nhãn độc lập bởi hai người. Nguồn và hash ảnh của các ghi chú ở `review/visual_findings.json`. Nhãn gốc được giữ nguyên.\n\n",
              "**25 ô nhãn chắc có nhiều edit nhất trong snapshot**\n\n", table(hardest[["Ảnh / ô", "Edit", "Cờ", "Nhãn", "Dự đoán"]]),
              "\n\nDanh sách đầy đủ: [hồ sơ 721 ảnh](../../../results_baigiai_v5_full/review/index.html), `cells.csv`, `remaining_errors.csv`, `error_categories.csv`, `error_slices.csv`, `clean_confusions.csv`. Bảng tổng hợp chỉ chọn 25 ví dụ để đọc; không loại các lỗi còn lại khỏi dữ liệu đánh giá.\n\n",
              "**Hướng xử lý từ lỗi quan sát**\n\n",
              "1. Giữ kiểm tra cấu trúc và provenance; chưa chọn v5 làm mặc định nếu CER nội dung/tổng hồi quy.\n",
              "2. Ô nghi trống hoặc có bất đồng: kiểm tra ảnh/đọc lại; hard skip theo ngưỡng hậu nghiệm phải xác nhận ở dữ liệu mới.\n",
              "3. Gạch xóa: gán nhãn vùng giữ/hủy; tránh quyết định bỏ cả ô vì có một phần bị gạch.\n",
              "4. Dấu/chữ và công thức: crop dòng/vùng, thử recognizer chuyên biệt rồi fine-tune với nhãn phù hợp.\n",
              "5. Không gom w/omega hoặc các ký hiệu có thể khác nghĩa chỉ để giảm điểm lỗi. Đánh giá riêng lỗi serialization và nhãn mơ hồ.\n\n",
              "Kết quả các biến thể guard/consensus và giới hạn thăm dò ở [kết quả thực nghiệm](execution-results.md); phương pháp nghiên cứu ở [research](research-ocr-handwriting.md).\n"]
    dest = ROOT / "docs/analysis/2026-10-15" / args.report
    dest.write_text("".join(parts).replace("results_baigiai_v5_full", args.run), encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()
