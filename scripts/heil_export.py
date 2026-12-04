"""Cắt ảnh từng từ (đã xóa dòng kẻ in) của các ô thật một split để chạy bộ phân loại từ bị gạch của Heil et al.
(scripts/heil_score.py). Chạy trong venv của dự án:  python -X utf8 scripts/heil_export.py test <thư mục ra>"""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT); sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from PIL import Image
import eval_strike_localize as E
import src.strike_localize as SL
split, out = sys.argv[1], sys.argv[2]
os.makedirs(f"{out}/{split}", exist_ok=True)
probs = {}
for ds in E.DS:
    for l in open(E.TRACE / ds / "trace_v8.jsonl", encoding="utf-8"):
        q = json.loads(l)
        if q["sample_id"] in E.SPLITS[split]:
            probs[q["sample_id"]] = [c["stage2"]["crossout_prob"] for c in q["cells"]]
idx = []
for sid in sorted(E.SPLITS[split]):
    cells = E.page_cells(sid)
    if not cells or sid not in probs or len(probs[sid]) != len(cells):
        continue
    for ci, ((cp, q), pr) in enumerate(zip(cells, probs[sid])):
        im = Image.open(cp).convert("L")
        M, lines, oy, ox = SL.prepare(im)
        g = np.asarray(im)
        full = np.zeros_like(g, bool)
        up = np.repeat(np.repeat(M, 2, 0), 2, 1)
        full[oy:oy + up.shape[0], ox:ox + up.shape[1]] = up[:g.shape[0] - oy, :g.shape[1] - ox]
        clean = np.where(full, g, 255).astype(np.uint8)
        words = []
        for li, (a, b) in enumerate(lines):
            for wi, (x0, x1) in enumerate(SL.words(M, a, b)):
                X0, X1, Y0, Y1 = ox + 2 * x0 - 4, ox + 2 * x1 + 6, oy + 2 * a - 4, oy + 2 * b + 4
                crop = clean[max(0, Y0):Y1, max(0, X0):X1]
                ys = np.where((crop < 255).any(axis=1))[0]
                if ys.size == 0:
                    continue
                crop = crop[max(0, ys[0] - 4):ys[-1] + 5]
                f = f"{split}/{sid}_c{ci}_l{li}_w{wi}.png"
                Image.fromarray(crop).save(f"{out}/{f}")
                words.append(dict(f=f, bbox=[X0, Y0, X1, Y1], w=int(X1 - X0)))
        idx.append(dict(sid=sid, ci=ci, path=str(cp), y=bool(q.get("gach_xoa")), mlp=pr,
                        gx=q.get("gach_xoa") or [], text=q.get("noi_dung") or "", words=words))
json.dump(idx, open(f"{out}/{split}.json", "w", encoding="utf-8"), ensure_ascii=False)
print(split, len(idx), "ô", sum(len(c["words"]) for c in idx), "từ")
