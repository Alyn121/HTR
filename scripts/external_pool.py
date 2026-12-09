"""Bước 2 lọc công thức ngoài: dựng tập ứng viên cho model nhỏ đọc, rồi chọn mẫu theo độ khó.

  python -X utf8 scripts/external_pool.py build    # rule_pass.jsonl → data/external/pool + dist/ext_pool.zip
  python -X utf8 scripts/external_pool.py select --preds data/external/pool/preds.jsonl

build: lấy ~10k mẫu theo hạn mức (HME100K điểm >= 5 lấy hết, HME100K điểm 3–4, MathWriting điểm >= 5),
       chép ảnh về pool/images/<key>.png, ghi pool.jsonl {key, src, id, bucket, latex, score}, nén zip để đưa lên Drive.
select: so bản đọc của model nhỏ (notebook tools/colab/ext_math_filter.ipynb (còn trong lịch sử git)) với nhãn:
       d = edit distance / độ dài nhãn (sau chuẩn hóa gt_v3, bỏ dấu cách)
       d == 0 → dễ (giữ một phần nhỏ), 0 < d <= HARD_MAX → khó mà học được (giữ hết), d > HARD_MAX → nghi nhãn/ảnh hỏng (bỏ).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageOps
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from filter_external_math import normalize  # noqa: E402

EXT = ROOT / "data/external"
POOL = EXT / "pool"
QUOTA = [("hme_hi", lambda r: r["src"] == "hme100k" and r["score"] >= 5, 10**9),
         ("hme_mid", lambda r: r["src"] == "hme100k" and 3 <= r["score"] <= 4, 3000),
         ("mw_hi", lambda r: r["src"].startswith("mathwriting") and r["score"] >= 5, None)]  # None = phần còn lại
POOL_SIZE = 10_000
HARD_MAX = 0.5
EASY_KEEP = 0.15  # tỉ lệ mẫu "dễ" giữ lại để model không quên dạng đơn giản
FENCE = re.compile(r"^```(?:latex|tex)?\s*|\s*```$")
B = chr(92)
WRAP = re.compile(r"^(\$\$?|" + re.escape(B + "(") + "|" + re.escape(B + "[") + r")\s*|\s*(\$\$?|"
                  + re.escape(B + ")") + "|" + re.escape(B + "]") + r")$")


def key_of(r: dict) -> str:
    return f"{r['src']}__{r['id'].replace('/', '_')}"


def clean_pred(text: str) -> str:
    """Bỏ rào ```latex, $...$, \\( \\) mà model nhỏ hay thêm; giữ dòng đầu không rỗng."""
    t = FENCE.sub("", (text or "").strip()).strip()
    t = next((ln.strip() for ln in t.splitlines() if ln.strip()), "")
    return WRAP.sub("", t).strip()


def dist(pred: str, latex: str) -> float:
    a = normalize(clean_pred(pred)).replace(" ", "")
    b = latex.replace(" ", "")
    return Levenshtein.distance(a, b) / max(len(b), 1)


def build(seed: int) -> None:
    rows = [json.loads(line) for line in (EXT / "filtered/rule_pass.jsonl").open(encoding="utf-8")]
    rnd = random.Random(seed)
    picked: list[dict] = []
    for name, cond, cap in QUOTA:
        xs = [r for r in rows if cond(r)]
        rnd.shuffle(xs)
        n = min(len(xs), cap if cap is not None else POOL_SIZE - len(picked))
        picked += [{**r, "bucket": name} for r in xs[:n]]
        print(f"{name}: {n}/{len(xs)}")
    if POOL.exists():
        shutil.rmtree(POOL)
    (POOL / "images").mkdir(parents=True)
    with (POOL / "pool.jsonl").open("w", encoding="utf-8") as fo:
        for r in picked:
            k = key_of(r)
            if r["src"].startswith("mathwriting"):
                # Bản Kaggle willcsc/mathwriting vẽ InkML với trục y ngược: ảnh lộn ngược (số mũ nằm dưới, tử/mẫu
                # đảo chỗ; kiểm 4 mẫu so với nhãn). Lật dọc lại cho đúng chiều.
                ImageOps.flip(Image.open(ROOT / r["image"])).save(POOL / "images" / f"{k}.png")
            else:
                shutil.copyfile(ROOT / r["image"], POOL / "images" / f"{k}.png")
            fo.write(json.dumps({"key": k, "src": r["src"], "id": r["id"], "bucket": r["bucket"],
                                 "latex": r["latex"], "score": r["score"]}, ensure_ascii=False) + "\n")
    out = ROOT / "dist/ext_pool.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:  # PNG đã nén sẵn
        for p in sorted(POOL.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(EXT).as_posix())  # giải nén ra pool/...
    print(f"pool {len(picked)} mẫu → {POOL}; zip {out.stat().st_size / 2**20:.0f} MB → {out}")


RULE_QUOTA = {"hme_hi": 10**9, "hme_mid": 1000, "mw_hi": 1500}  # HME100K = ảnh chụp thật → ưu tiên


def select_rules(seed: int) -> None:
    """Chọn KHÔNG cần model đọc thử: bỏ nhãn trùng + ảnh quá nhỏ, rồi lấy theo hạn mức nhóm (điểm cấu trúc đã lọc
    ở bước build). ponytail: không loại được nhãn sai / mẫu quá dễ như `select`; dùng `select` khi có preds Gemma."""
    from PIL import Image
    rnd = random.Random(seed)
    pool = [json.loads(line) for line in (POOL / "pool.jsonl").open(encoding="utf-8")]
    rnd.shuffle(pool)
    seen, keep, by, drop = set(), [], {}, {"dup": 0, "small": 0}
    for r in pool:
        if r["latex"] in seen:
            drop["dup"] += 1
            continue
        w, h = Image.open(POOL / "images" / f"{r['key']}.png").size
        if w < 40 or h < 16:
            drop["small"] += 1
            continue
        if by.get(r["bucket"], 0) >= RULE_QUOTA[r["bucket"]]:
            continue
        seen.add(r["latex"])
        by[r["bucket"]] = by.get(r["bucket"], 0) + 1
        keep.append({**r, "pred": None, "d": None, "image": f"data/external/pool/images/{r['key']}.png"})
    with (EXT / "selected.jsonl").open("w", encoding="utf-8") as fo:
        for r in keep:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"chọn theo luật {len(keep)} mẫu {by} | bỏ {drop} → {EXT / 'selected.jsonl'}")


def scan_look(src: Path, dst: Path, rnd: random.Random) -> None:
    """MathWriting là nét bút điện tử đen dày trên nền trắng tinh: thu nhỏ về cỡ ảnh chụp, mực xanh/đen,
    nền giấy ngả màu + nhiễu + mờ nhẹ, cho gần ảnh bài làm quét (HME100K không cần)."""
    import numpy as np
    from PIL import Image, ImageFilter
    im = Image.open(src).convert("L")
    h = rnd.randint(90, 150)
    im = im.resize((max(1, round(im.width * h / im.height)), h), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32) / 255.0                  # 1 = nền, 0 = mực
    a = np.clip(a * 1.8 - 0.8, 0, 1)                              # thu nhỏ làm nét xám nhạt: kéo đậm lại như mực thật
    ink = np.array(rnd.choice([(25, 35, 110), (35, 35, 40), (20, 50, 140)]), np.float32)
    paper = np.array([rnd.randint(232, 250)] * 3, np.float32) - np.array([0, rnd.randint(0, 6), rnd.randint(4, 14)])
    rgb = a[..., None] * paper + (1 - a[..., None]) * ink
    rgb += np.random.default_rng(rnd.randrange(2**31)).normal(0, rnd.uniform(3, 8), rgb.shape)
    out = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(rnd.uniform(0.3, 0.8)))
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst)


def select(preds_path: Path, seed: int) -> None:
    pool = {r["key"]: r for r in map(json.loads, (POOL / "pool.jsonl").open(encoding="utf-8"))}
    preds = {r["key"]: r["pred"] for r in map(json.loads, preds_path.open(encoding="utf-8"))}
    bins: dict[str, list[dict]] = {"easy": [], "hard": [], "noisy": [], "missing": []}
    for k, r in pool.items():
        if k not in preds:
            bins["missing"].append(r)
            continue
        d = dist(preds[k], r["latex"])
        r = {**r, "pred": clean_pred(preds[k]), "d": round(d, 3)}
        bins["easy" if d == 0 else "hard" if d <= HARD_MAX else "noisy"].append(r)
    rnd = random.Random(seed)
    easy = rnd.sample(bins["easy"], int(len(bins["easy"]) * EASY_KEEP))
    keep = bins["hard"] + easy
    with (EXT / "selected.jsonl").open("w", encoding="utf-8") as fo:
        for r in keep:
            fo.write(json.dumps({**r, "image": f"data/external/pool/images/{r['key']}.png"}, ensure_ascii=False) + "\n")
    with (EXT / "noisy_review.jsonl").open("w", encoding="utf-8") as fo:  # để rà tay vài mẫu
        for r in sorted(bins["noisy"], key=lambda x: -x["d"])[:300]:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    by: dict[str, int] = {}
    for r in keep:
        by[r["bucket"]] = by.get(r["bucket"], 0) + 1
    print({k: len(v) for k, v in bins.items()}, f"→ giữ {len(keep)} (khó {len(bins['hard'])} + dễ {len(easy)})")
    print("theo nhóm:", by, "→", EXT / "selected.jsonl")


EXT_PROMPT = ("Ảnh là MỘT biểu thức toán viết tay. Chép nguyên văn sang LaTeX theo chuẩn gt_v3 (\\frac, ngoặc nhọn cho "
              "mũ và chỉ số x^{2}, x_{1}), bọc trong $...$. Chỉ xuất biểu thức, không giải thích.")


def rows(out_path: Path) -> None:
    """selected.jsonl → dòng train cùng khuôn build_ft_dataset (system v8, 1 ảnh, đích $latex$)."""
    import yaml
    system = yaml.safe_load((ROOT / "configs_1026/gemma-4-31b-it-v8.yaml").read_text(encoding="utf-8"))["system_instruction"]
    sel = [json.loads(line) for line in (EXT / "selected.jsonl").open(encoding="utf-8")]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(3407)
    with out_path.open("w", encoding="utf-8") as fo:
        for r in sel:
            img = r["image"]
            if r["src"].startswith("mathwriting"):
                img = f"data/external/pool/aug/{r['key']}.png"
                scan_look(ROOT / r["image"], ROOT / img, rnd)
            fo.write(json.dumps({"id": "ext__" + r["key"], "kind": "ext", "mode": "formula", "system": system,
                                 "prompt": EXT_PROMPT, "images": [img], "split": "train", "del_mode": "tag",
                                 "target": f"${r['latex']}$", "ext": {"src": r["src"], "bucket": r["bucket"], "d": r["d"]}},
                                ensure_ascii=False) + "\n")
    print(f"{len(sel)} dòng công thức ngoài → {out_path}")


def demo() -> None:
    assert clean_pred("```latex\nx^{2}\n```") == "x^{2}"
    assert clean_pred(B + "( " + B + "frac{1}{2} " + B + ")") == B + "frac{1}{2}"
    assert clean_pred("$a_{1}$") == "a_{1}"
    assert dist("x^2", "x^{2}") == 0
    gt = "r_{P}^{1}=" + B + "frac{7}{24}"
    assert 0 < dist("r_{P}^{" + B + "prime}=" + B + "frac{7}{24}", gt) <= HARD_MAX


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "select", "select-rules", "rows"])
    ap.add_argument("--preds", default=str(POOL / "preds.jsonl"))
    ap.add_argument("--rows-out", default=str(ROOT / "data/ft_v8/ext.jsonl"))
    ap.add_argument("--seed", type=int, default=3407)
    a = ap.parse_args()
    demo()
    if a.cmd == "build":
        build(a.seed)
    elif a.cmd == "select":
        select(Path(a.preds), a.seed)
    elif a.cmd == "select-rules":
        select_rules(a.seed)
    else:
        rows(Path(a.rows_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
