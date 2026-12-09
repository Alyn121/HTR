"""Tải từ thư mục Google Drive CÔNG KHAI, không cần đăng nhập (trang embeddedfolderview + gdown).

    python tools/vast/drive_public.py ls   <folder_id> [đường/dẫn/con]
    python tools/vast/drive_public.py get  <folder_id> <đường/dẫn/con> <thư mục đích>     (đệ quy)
    python tools/vast/drive_public.py file <folder_id> <đường/dẫn/file> <file đích>

Drive hay có nhiều bản trùng tên (đồng bộ Colab lặp, "x (1).json"): mỗi tên chỉ tải MỘT bản, lỗi thì thử bản trùng khác.
Các bản trùng của adapter khóa luận đã đối chiếu hash là giống hệt nhau (09/12/2026). Google chặn khi tải dồn dập
("many accesses") → chờ 60 s rồi thử lại.
"""
from __future__ import annotations

import collections
import html
import re
import sys
import time
import urllib.request
from pathlib import Path

ENTRY = re.compile(r'<a href="https://drive\.google\.com/(drive/folders|file/d)/([\w-]+)[^"]*"[^>]*>.*?'
                   r'<div class="flip-entry-title">(.*?)</div>', re.S)
DUP = re.compile(r" \(\d+\)(?=\.\w+$)")


def ls(fid: str) -> list[tuple[str, str, bool]]:
    """[(tên, id, là thư mục)] của một thư mục công khai."""
    t = urllib.request.urlopen(f"https://drive.google.com/embeddedfolderview?id={fid}", timeout=60).read().decode("utf-8")
    return [(html.unescape(n), i, kind == "drive/folders") for kind, i, n in ENTRY.findall(t)]


def walk(fid: str, sub: str) -> str:
    for part in [p for p in sub.split("/") if p]:
        hit = [i for n, i, d in ls(fid) if n == part and d]
        if not hit:
            raise SystemExit(f"không thấy thư mục {part!r}")
        fid = hit[0]
    return fid


def fetch(ids: list[str], out: Path):
    import gdown
    out.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(6):
        i = ids[attempt % len(ids)]
        try:
            gdown.download(id=i, output=str(out), quiet=True)
            if out.exists() and out.stat().st_size:
                print("OK", out, flush=True)
                return
        except Exception as e:
            print(f"  lỗi {out.name} ({type(e).__name__}), chờ 60 s rồi thử lại", flush=True)
            time.sleep(60)
    raise SystemExit(f"không tải được {out}")


def get(fid: str, dest: Path):
    groups = collections.defaultdict(list)
    for name, i, is_dir in ls(fid):
        if is_dir:
            get(i, dest / name)
        else:
            groups[DUP.sub("", name)].append(i)
    for name, ids in groups.items():
        if not (dest / name).exists():
            fetch(ids, dest / name)


if __name__ == "__main__":
    cmd, root, sub = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else ""
    if cmd == "ls":
        for n, _, d in ls(walk(root, sub)):
            print(("[thư mục] " if d else "          ") + n)
    elif cmd == "get":
        get(walk(root, sub), Path(sys.argv[4]))
    elif cmd == "file":
        folder, _, name = sub.rpartition("/")
        ids = [i for n, i, d in ls(walk(root, folder)) if DUP.sub("", n) == name and not d]
        if not ids:
            raise SystemExit(f"không thấy {sub}")
        out = Path(sys.argv[4])
        if not out.exists():
            fetch(ids, out)
