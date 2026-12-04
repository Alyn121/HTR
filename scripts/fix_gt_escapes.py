"""Sửa lỗi escape JSON trong nhãn final của baigiai_2026_10_26: lệnh LaTeX bị đọc thành ký tự điều khiển
khi tạo nhãn ("\\rightarrow" viết thành "\rightarrow" → CR + "ightarrow", "\\beta" → backspace + "eta", ...).

python -X utf8 scripts/fix_gt_escapes.py            # xem trước
python -X utf8 scripts/fix_gt_escapes.py --apply    # ghi, backup vào _work/backups/<ngày>_escape_fix/

Chỉ sửa _work/final (nguồn mà score_run1453.py chấm). KHÔNG sửa data/baigiai_2026_10_26_run1453/labels:
manifest của các run lưu hash nhãn đó, đổi sẽ làm run đang dở không chạy tiếp được.
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "data" / "baigiai_2026_10_26" / "_work" / "final"
CTRL = {"\x07": "a", "\x08": "b", "\x0b": "v", "\x0c": "f"}
NL_MACROS = r"(?:eq|abla|u|ot|eg|i|ewline)\b"


def fix(s: str) -> str:
    s = re.sub("[\x07\x08\x0b\x0c]", lambda m: "\\" + CTRL[m.group()], s)
    s = re.sub(r"\t(?=[A-Za-z])", r"\\t", s)  # ponytail: tab thật đứng trước chữ cũng bị đổi; GT không có tab thật
    s = re.sub(r"\r(?=[A-Za-z])", r"\\r", s)
    # \n chỉ sửa trong $...$ và trước tên lệnh biết trước: xuống dòng thật ngoài công thức là hợp lệ
    return re.sub(r"\$[^$]*\$", lambda m: re.sub(r"\n(?=" + NL_MACROS + ")", r"\\n", m.group()), s)


def fix_obj(x):
    if isinstance(x, str):
        return fix(x)
    if isinstance(x, list):
        return [fix_obj(v) for v in x]
    if isinstance(x, dict):
        return {k: fix_obj(v) for k, v in x.items()}
    return x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    backup = FINAL.parent / "backups" / f"{datetime.date.today():%Y%m%d}_escape_fix"
    changed = 0
    for p in sorted(FINAL.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        nd = fix_obj(d)
        if nd == d:
            continue
        changed += 1
        print(p.stem)
        if a.apply:
            backup.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, backup / p.name)
            p.write_text(json.dumps(nd, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{changed} trang {'đã sửa, backup ở ' + str(backup) if a.apply else 'cần sửa (thêm --apply để ghi)'}")
    return 0


def _selftest() -> None:
    assert fix("A \rightarrow B") == r"A \rightarrow B"
    assert fix("$\x08ecause$ $\x07lpha$ $\x0crac{1}{2}$ $\x08egin{pmatrix}$") == \
        r"$\because$ $\alpha$ $\frac{1}{2}$ $\begin{pmatrix}$"
    assert fix("i $\neq$ p\nif x") == "i $\\neq$ p\nif x"  # \n ngoài $ giữ nguyên
    assert fix("dòng 1\r\ndòng 2") == "dòng 1\r\ndòng 2"
    assert fix("$a\n b$") == "$a\n b$"


if __name__ == "__main__":
    _selftest()
    sys.exit(main())
