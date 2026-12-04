"""Bước 2b (định vị gạch xóa) và ghép vùng tràn lề: bộ định vị trên ảnh tổng hợp, và một lượt chạy thật của
run_pipeline_v8 với máy chủ giả trên trang phiếu A có chữ dưới khung (lop05_bai02_0047)."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.strike_localize import erase_strikes, erase_strikes_on_page, localize_strikes

ROOT = Path(__file__).resolve().parents[1]
SEEN = []


def _cell(strike: bool) -> Image.Image:
    """Ô giả 1200x160: cột nhãn, một dòng 'chữ' gồm các nét đứng, dòng kẻ chấm; tùy chọn một nét gạch ngang qua chữ."""
    im = Image.new("RGB", (1200, 160), (250, 250, 250))
    d = ImageDraw.Draw(im)
    d.line((110, 0, 110, 160), fill=(0, 0, 0), width=3)              # vạch cột nhãn
    for x in range(200, 900, 28):                                     # nét chữ đứng
        d.line((x, 50, x + 6, 110), fill=(20, 20, 90), width=4)
    for x in range(120, 1190, 6):                                     # dòng kẻ chấm in sẵn
        d.point((x, 130), fill=(90, 90, 90))
        d.point((x + 1, 130), fill=(90, 90, 90))
    if strike:
        d.line((300, 80, 700, 84), fill=(20, 20, 90), width=5)
    return im


def test_localize_finds_strike_and_ignores_guide_line():
    assert localize_strikes(_cell(False)) == []
    boxes = localize_strikes(_cell(True))
    assert len(boxes) == 1
    x0, _, x1, _ = boxes[0]["bbox"]
    assert x0 <= 310 and x1 >= 690                     # khung phủ đúng đoạn bị gạch
    er = np.asarray(erase_strikes(_cell(True), boxes).convert("L"))
    assert er[50:110, 320:680].min() > 200            # đoạn bị gạch đã bị tô nền


def test_erase_on_page_shifts_cell_boxes_to_page_rows():
    # trang = 2 ô xếp dọc, ô thứ 2 (bắt đầu ở y=160) có gạch: khung toạ độ ô phải được che đúng chỗ trên trang
    page = Image.new("RGB", (1200, 320), (250, 250, 250))
    page.paste(_cell(False), (0, 0))
    page.paste(_cell(True), (0, 160))
    rows = [(0, 160), (160, 320)]
    boxes = [[], localize_strikes(_cell(True))]
    er = np.asarray(erase_strikes_on_page(page, rows, boxes).convert("L"))
    assert er[160 + 50:160 + 110, 320:680].min() > 200   # đoạn gạch ở ô 2 đã bị che trên ảnh trang
    assert er[50:110, 320:680].min() < 100               # ô 1 (cùng cột, không gạch) giữ nguyên chữ
    assert erase_strikes_on_page(page, rows, [[], []]) is page


class Fake(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(body["messages"])
        out = {"choices": [{"message": {"content": "Câu 11: a\nCâu 12: b <del>xoá</del>\nCâu ?: c"}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_extent_ignores_skewed_table_border_but_keeps_text(tmp_path):
    """Vệt viền đáy bảng nghiêng (mỏng, sát mép) không phải chữ tràn lề; dòng chữ thật bên dưới thì vẫn nhận."""
    from src.blocks_v8 import bottom_handwriting_extent
    im = Image.new("L", (1000, 600), 250)
    d = ImageDraw.Draw(im)
    for i in range(4):                                                # đáy bảng y=200, ảnh nghiêng → 4 đoạn so le
        d.line((i * 250, 212 + i * 2, i * 250 + 240, 212 + i * 2), fill=40, width=2)
    p = tmp_path / "page.png"
    im.save(p)
    assert not bottom_handwriting_extent(p, [(50, 200)])["has_ink"]
    for x in range(100, 700, 20):                                     # dòng chữ viết tay dưới bảng
        d.line((x, 300, x + 8, 350), fill=30, width=3)
    im.save(p)
    assert bottom_handwriting_extent(p, [(50, 200)])["has_ink"]


def test_refuses_to_resume_old_run_without_mode(tmp_path, monkeypatch):
    """Thư mục có predictions.jsonl của lượt cũ (không có run_mode.json) → dừng, không trộn với chế độ mới."""
    import pytest
    from scripts import run_pipeline_v8 as rp8
    out = tmp_path / "o"
    out.mkdir()
    (out / "predictions.jsonl").write_text('{"sample_id": "x"}\n', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--config", "configs_1026/gemma-4-31b-it-v8.yaml", "--out", str(out),
                                      "--openai-base", "http://127.0.0.1:9/v1", "--limit", "1"])
    with pytest.raises(SystemExit, match="chế độ khác"):
        rp8.main()


def test_pipeline_reuses_saved_strike_boxes(tmp_path, monkeypatch):
    """--strike-from: dùng lại điểm và khung gạch đã lưu (không chạy U-Net), ghi rõ nguồn vào run_mode."""
    from scripts import run_pipeline_v8 as rp8
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    ids = tmp_path / "ids.txt"
    ids.write_text("lop05_bai02_0047", encoding="utf-8")
    src = tmp_path / "src.jsonl"
    src.write_text(json.dumps({"sample_id": "lop05_bai02_0047", "strike_scores": [0.97, 0.01],
                               "strike_boxes": [[[300, 40, 700, 90]], []]}) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--config", "configs_1026/gemma-4-31b-it-v8.yaml", "--out", str(tmp_path / "o"),
                                      "--openai-base", f"http://127.0.0.1:{srv.server_port}/v1", "--ids", str(ids),
                                      "--workers", "1", "--strike-mode", "erase", "--strike-from", str(src),
                                      "--no-save-inputs"])
    rp8.main()
    srv.shutdown()
    rec = json.loads((tmp_path / "o/predictions.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert not rec.get("error"), rec.get("error")
    assert rec["strike_model"] == "unet_reused"
    assert [[list(b) for b in bs] for bs in rec["strike_boxes"]] == [[[300, 40, 700, 90]], []]
    mode = json.loads((tmp_path / "o/run_mode.json").read_text(encoding="utf-8"))
    assert mode["strike_from"] == str(src) and mode["unet"]["th_high"] == 0.885


def test_hint_strike_confidence_tiers():
    from src.pipeline_logger import Stage2FlagsTrace
    from src.reask_crop_v8 import build_dynamic_page_hint
    s2 = [Stage2FlagsTrace(crossout_prob=p) for p in (0.95, 0.6, 0.7, 0.1)]
    h = build_dynamic_page_hint(s2, crossout_threshold=0.5, strike_cells=[0], weak_strike_cells=[1], plain_cells=[2],
                                strike_mode="del")
    assert "[#1]" in h and "độ tin cậy cao" in h                 # khung đỏ, ConvMLP chắc
    assert "[#2]" in h and "THẤP" in h                           # khung đỏ, ConvMLP chưa chắc
    assert "[#3]" in h and "không khoanh được" in h              # không khung, chỉ nhắc chung
    assert "#4" not in h


def test_pipeline_extends_last_cell_without_merging_text(tmp_path, monkeypatch):
    """Mặc định: kéo dài ảnh ô cuối phủ chữ dưới bảng, nhưng chữ đó vẫn là khối `Câu ?` riêng như nhãn."""
    from scripts import run_pipeline_v8 as rp8
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    ids = tmp_path / "ids.txt"
    ids.write_text("lop05_bai02_0047", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--config", "configs_1026/gemma-4-31b-it-v8.yaml", "--out", str(tmp_path / "o"),
                                      "--openai-base", f"http://127.0.0.1:{srv.server_port}/v1", "--ids", str(ids),
                                      "--workers", "1"])
    rp8.main()
    srv.shutdown()
    rec = json.loads((tmp_path / "o/predictions.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert not rec.get("error"), rec.get("error")
    assert rec["strike_mode"] == "del"
    assert rec["margin_extended_into"] == 1                     # ảnh ô cuối (ô #2) đã kéo dài xuống phần lề
    assert "Câu ?: c" in rec["prediction"]                       # không nối vào câu cuối
    assert "xoá" not in rec["prediction"]                        # chữ trong <del> bị bỏ khỏi đầu ra cuối
    content = SEEN[-1][-1]["content"]
    assert sum(c.get("type") == "image_url" for c in content) == 3   # ảnh trang + 2 ảnh ô (ô cuối đã kéo dài)
    text = " ".join(c.get("text", "") for c in content if c.get("type") == "text")
    assert "đã được kéo dài xuống" in text and "KHÔNG chép nối" in text


def test_grow_boxes_covers_struck_word_but_not_short_marks():
    from PIL import Image, ImageDraw
    from src.strike_localize import grow_boxes
    im = Image.new("RGB", (600, 200), "white")
    d = ImageDraw.Draw(im)
    for x in range(100, 400, 30):              # "chữ" cao 40 px, nối nhau bởi nét gạch ngang ở giữa
        d.rectangle((x, 80, x + 12, 120), fill="black")
    d.line((95, 100, 410, 100), fill="black", width=6)
    thin = {"bbox": (95, 96, 412, 106), "mean": 0.95}
    g = grow_boxes(im, [thin])[0]["bbox"]
    assert g[1] <= 82 and g[3] >= 118 and g[0] >= 80 and g[2] <= 430      # phủ hết chiều cao chữ, không lan xa
    short = {"bbox": (500, 90, 520, 110), "mean": 0.95}                   # khung ngắn (dấu |): giữ nguyên
    assert grow_boxes(im, [short])[0]["bbox"] == short["bbox"]
