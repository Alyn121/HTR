"""Build a 721-page review index from the latest completed v5 evaluation."""
from __future__ import annotations

import argparse
from collections import Counter
import html
import json
import os
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import load_runs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results_baigiai_v5_full")
    args = ap.parse_args()
    folder = ROOT / args.run
    report = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
    cells = pd.read_csv(folder / "cells.csv", keep_default_na=False)
    groups = {sid: group for sid, group in cells.groupby("sample_id")}
    # The evaluator's fixed ID set is the quality snapshot. Later arrivals
    # remain visible as pending evaluation, not silently treated as correct.
    evaluated = set(report["evaluated_ids"])
    runs = load_runs([f"v5={folder / 'predictions.jsonl'}"])["v5"]
    out = folder / "review"
    pages = out / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    findings_path = out / "visual_findings.json"
    findings = json.loads(findings_path.read_text(encoding="utf-8"))["findings"] if findings_path.exists() else []
    escape = lambda text: html.escape(str(text))
    index_rows, counts = [], Counter()
    ids = sorted(p.stem for p in (ROOT / "data/baigiai/labels/test").glob("*.txt"))
    for ix, sid in enumerate(ids):
        row = runs.get(sid)
        status = ("not_recorded" if row is None else "api_error" if row.get("error") else
                  "evaluated" if sid in evaluated else "awaiting_evaluation")
        group = groups.get(sid)
        flags = sorted({flag for value in group["flags"] for flag in value.split("|") if flag}) if group is not None else []
        error_count = int((pd.to_numeric(group.dist) > 0).sum()) if group is not None else 0
        visual_findings = [r for r in findings if r["sample_id"] == sid]
        edits = int(pd.to_numeric(group.dist).sum()) if group is not None else 0
        counts[status] += 1
        path = pages / f"{sid}.html"
        image_path = ROOT / "data/baigiai/images/test" / f"{sid}.png"
        image_link = Path(os.path.relpath(image_path, path.parent)).as_posix()
        label = (ROOT / "data/baigiai/labels/test" / f"{sid}.txt").read_text(encoding="utf-8")
        navigation = ['<a href="../index.html">Danh sách 721 ảnh</a>']
        for offset, title in [(-1, "Trước"), (1, "Sau")]:
            if 0 <= ix + offset < len(ids):
                navigation.append(f'<a href="{ids[ix + offset]}.html">{title}</a>')
        sections = [f'<!doctype html><meta charset="utf-8"><title>{escape(sid)}</title>',
                    '<style>body{font:16px system-ui;margin:20px}nav{display:flex;gap:24px}.columns{display:grid;grid-template-columns:1fr 1fr;gap:20px}img{max-width:100%;position:sticky;top:0}pre{white-space:pre-wrap;overflow-wrap:anywhere}td,th{border:1px solid #bbb;padding:8px;vertical-align:top}table{border-collapse:collapse;width:100%}.bad{background:#fff2e6}@media(max-width:900px){.columns{display:block}}</style>',
                    '<nav>' + ' | '.join(navigation) + '</nav>',
                    f'<h1>{escape(sid)}</h1><p>{escape(status)}; {error_count} ô có edit; {edits} edit.</p>',
                    '<p>Phân loại tự động. Chưa coi là đã rà thị giác từng ô. Nhãn uncertain và cờ ngữ cảnh không đồng nghĩa lỗi OCR đã xác nhận.</p>',
                    f'<div class="columns"><div><a href="{image_link}"><img src="{image_link}" alt="Ảnh gốc"></a></div><div>',
                    f'<details open><summary>Nhãn hiện tại</summary><pre>{escape(label)}</pre></details>',
                    f'<details open><summary>Dự đoán v5</summary><pre>{escape(row.get("prediction", "") if row else "Chưa có kết quả")}</pre></details>']
        if visual_findings:
            sections.append('<h2>Đã xem ảnh bằng trợ lý</h2><p>Đây là đối chiếu bằng trợ lý, chưa phải gán nhãn độc lập bởi người kiểm tra. Chỉ áp dụng cho phạm vi được ghi dưới đây.</p>')
            for finding in visual_findings:
                sections.append(f'<p><strong>{escape(finding["category"])}</strong> ({escape(finding["scope"])}): {escape(finding["finding"])}</p>')
        if row and row.get("error"):
            sections.append(f'<p>Lỗi API: {escape(row["error"])}</p>')
        if group is not None:
            sections.append('<h2>Đối chiếu từng ô</h2><table><tr><th>Ô / số câu</th><th>Nhãn</th><th>Dự đoán</th><th>Phân loại</th><th>Edit</th></tr>')
            for cell in group.to_dict("records"):
                cls = ' class="bad"' if float(cell["dist"]) > 0 else ''
                sections.append(f'<tr{cls}><td>{escape(cell.get("gt_head"))} / {escape(cell.get("pred_head"))}</td><td><pre>{escape(cell["gt"])}</pre></td><td><pre>{escape(cell["pred"])}</pre></td><td>{escape(cell["flags"])}</td><td>{escape(cell["dist"])}</td></tr>')
            sections.append('</table>')
        sections.append('</div></div>')
        path.write_text(''.join(sections), encoding="utf-8")
        index_rows.append({"sample_id": sid, "status": status, "error_cells": error_count,
                           "edit_chars": edits, "flags": "|".join(flags),
                           "visual_review_status": "assistant_findings_available" if visual_findings else "pending"})
    pd.DataFrame(index_rows).to_csv(out / "pages.csv", index=False, encoding="utf-8-sig")
    table_rows = ''.join(f'<tr data-status="{r["status"]}"><td><a href="pages/{r["sample_id"]}.html">{r["sample_id"]}</a></td><td>{r["status"]}</td><td>{r["error_cells"]}</td><td>{r["edit_chars"]}</td><td>{escape(r["flags"])}</td></tr>' for r in sorted(index_rows, key=lambda r: -r["edit_chars"]))
    index = ('<!doctype html><meta charset="utf-8"><title>Rà soát pipeline v5</title>'
             '<style>body{font:16px system-ui;margin:24px}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}input{width:70%;padding:10px}</style>'
             '<h1>Rà soát toàn bộ 721 ảnh — pipeline v5</h1>'
             '<p>Phân loại tự động, trạng thái rà ảnh bằng mắt còn pending. Các số edit dùng snapshot evaluator; kết quả mới đến cần chấm lại.</p>'
             f'<p>{escape(json.dumps(dict(counts), ensure_ascii=False))}</p>'
             '<input id="q" placeholder="Lọc theo ID, nhóm lỗi hoặc trạng thái API">'
             '<table><thead><tr><th>Ảnh</th><th>Trạng thái</th><th>Ô có edit</th><th>Edit</th><th>Cờ phân loại</th></tr></thead><tbody>'
             + table_rows + '</tbody></table>'
             '<script>document.querySelector("#q").addEventListener("input",e=>{const q=e.target.value.toLowerCase();document.querySelectorAll("tbody tr").forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q))})</script>')
    (out / "index.html").write_text(index, encoding="utf-8")
    print(json.dumps({"review_pages": len(ids), "statuses": dict(counts)}))


if __name__ == "__main__":
    main()
