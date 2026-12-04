"""Tổng hợp kết quả phân xử (results_exp/adjudicate/verdict_*.jsonl + _key.json):
nhãn đúng bao nhiêu, từng model đúng bao nhiêu, theo nhóm ô; nguyên nhân khó; nhãn sai ở đâu.

  python scripts/adjudicate_report.py
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results_exp/adjudicate"


def main() -> int:
    key = json.loads((D / "_key.json").read_text(encoding="utf-8"))
    rows = []
    for f in sorted(D.glob("verdict_*.jsonl")):
        for s in f.read_text(encoding="utf-8").splitlines():
            if not s.strip():
                continue
            v = json.loads(s)
            k = key[v["id"]]
            for x, src in k["labels"].items():
                rows.append({"id": v["id"], "group": k["group"], "phieu": k["phieu"], "src": src,
                             "ok": v["danh_gia"].get(x) == "dung", "loi": (v.get("loi") or {}).get(x, ""),
                             "conf": v.get("chac_chan"), "causes": ",".join(v.get("nguyen_nhan") or [])})
    df = pd.DataFrame(rows)
    n = df.id.nunique()
    print(f"{n} ô đã phân xử\n")
    print("Tỉ lệ ĐÚNG theo nguồn × nhóm ô (%):")
    t = df.pivot_table(index="group", columns="src", values="ok", aggfunc="mean") * 100
    t.loc["TẤT CẢ"] = df.groupby("src").ok.mean() * 100
    print(t.round(0).to_string())
    hi = df[df.conf != "thap"]
    print(f"\nChỉ tính ô người phân xử chắc (cao/vừa), n={hi.id.nunique()}:")
    print((hi.groupby("src").ok.mean() * 100).round(0).to_string())

    print("\nNguyên nhân ô khó (số ô có mã đó):")
    c = collections.Counter(x for s in df.drop_duplicates("id").causes for x in s.split(",") if x)
    print(dict(c.most_common()))
    print("\nNguyên nhân, chỉ ở ô mà NHÃN sai:")
    bad = df[(df.src == "NHAN") & ~df.ok]
    c2 = collections.Counter(x for s in df[df.id.isin(bad.id)].drop_duplicates("id").causes for x in s.split(",") if x)
    print(dict(c2.most_common()))
    print(f"\nNHÃN sai ở {len(bad)} ô — chỗ sai:")
    for r in bad.itertuples():
        print(f"  [{r.group}] {r.id} ({r.conf}): {r.loi}")
    print("\nKhi NHÃN sai, model nào đúng (số ô):")
    for src in sorted(set(df.src) - {"NHAN"}):
        print(f"  {src}: {int(df[(df.src == src) & df.id.isin(bad.id) & df.ok].shape[0])}/{len(bad)}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
