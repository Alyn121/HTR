import json

from tools.colab.ocr_bench import MODELS, assemble, cell_rows, clean, split_target, write_predictions

PAGE = {"cau": [{"so_cau": "11", "noi_dung": "a"}, {"so_cau": "12", "noi_dung": "b"},
                {"so_cau": None, "noi_dung": "lề", "vung": "ngoai_khung"}]}
ROW = {"id": "p1", "mode": "crops", "images": ["page.png", "b0.png", "b1.png", "b2.png"],
       "target": "Câu 11: x = 1\ny = 2\nCâu 12: [BLANK]\nCâu ?: chữ lề"}


def test_split_target_keeps_multiline_bodies():
    assert split_target(ROW["target"]) == ["x = 1\ny = 2", "[BLANK]", "chữ lề"]


def test_cell_rows_aligns_crops_to_questions():
    rows = cell_rows(ROW, PAGE)
    assert [(r["idx"], r["image"], r["target"]) for r in rows] == [(0, "b0.png", "x = 1\ny = 2"), (1, "b1.png", "[BLANK]"),
                                                                    (2, "b2.png", "chữ lề")]
    # thiếu ô lề: chỉ ghép các câu trong khung
    assert [r["idx"] for r in cell_rows({**ROW, "images": ROW["images"][:3]}, PAGE)] == [0, 1]
    assert cell_rows({**ROW, "images": ROW["images"][:2]}, PAGE) == []      # lệch số ô → đọc nguyên trang
    assert cell_rows({**ROW, "mode": "tiles"}, PAGE) == []


def test_clean_maps_model_conventions_to_labels():
    raw = "<think>\n</think>```markdown\nCâu 11: ~~3,5~~ \\(x^2\\) <u>ok</u>\n```"
    assert clean(raw) == "<del>3,5</del> $x^2$ ok"
    assert clean("[BLANK]") == ""


def test_assemble_and_predictions(tmp_path):
    assert assemble(PAGE, {0: "a", 2: "lề"}) == "Câu 11: a\nCâu 12:\nCâu ?: lề"
    cells = [{"key": "p1#0", "sid": "p1", "idx": 0, "text": "a", "error": None},
             {"key": "p1#1", "sid": "p1", "idx": 1, "text": "", "error": "oom"},
             {"key": "p2#-1", "sid": "p2", "idx": -1, "text": "Câu 11: z", "error": None}]
    (tmp_path / "cells.jsonl").write_text("\n".join(json.dumps(c) for c in cells), encoding="utf-8")
    assert write_predictions(tmp_path, {"p1": PAGE, "p2": PAGE, "p3": PAGE}, ["p1", "p2", "p3"]) == 2
    preds = [json.loads(line) for line in (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert preds == [{"sample_id": "p1", "prediction": "Câu 11: a\nCâu 12:\nCâu ?:"},
                     {"sample_id": "p2", "prediction": "Câu 11: z"}]


def test_loop_guard_collapses_runaway_repeats_but_keeps_short_real_repeats(tmp_path):
    from tools.colab.ocr_bench import collapse_loops
    loop = "x = 1 " + "\\lambda_{a}^{2}=1/2 " * 9
    assert collapse_loops(loop) == "x = 1 \\lambda_{a}^{2}=1/2 "
    real = "$[1/6, 1/6, 1/6]$ và $P_A = P_B = P_C$"   # lặp thật trong nhãn: đơn vị < 8 ký tự hoặc < 4 lần → giữ
    assert collapse_loops(real) == real
    (tmp_path / "cells.jsonl").write_text(json.dumps({"key": "p1#0", "sid": "p1", "idx": 0, "text": loop}),
                                          encoding="utf-8")
    write_predictions(tmp_path, {"p1": PAGE}, ["p1"], loop_guard=True, name="g.jsonl")
    write_predictions(tmp_path, {"p1": PAGE}, ["p1"])
    def read(name):
        return json.loads((tmp_path / name).read_text(encoding="utf-8"))["prediction"]
    assert read("g.jsonl").startswith("Câu 11: x = 1 \\lambda_{a}^{2}=1/2") and read("g.jsonl").count("lambda") == 1
    assert read("predictions.jsonl").count("lambda") == 9   # mặc định tắt: số cũ của khóa luận tái lập được


def test_export_unet_mode_keeps_only_confident_cells_and_grows():
    from PIL import Image, ImageDraw
    from scripts.export_v8_final_inputs import unet_boxes

    class FakeSeg:   # như StrikeSeg: cell(im) -> (điểm, [khung]); th_high = ngưỡng che của chế độ erase
        th_high = 0.885

        def cell(self, im):
            return (0.95, [{"bbox": (10, 18, 90, 22), "mean": 0.97}]) if im.info.get("strike") else (0.5, [{"bbox": (1, 1, 5, 5)}])
    im = Image.new("RGB", (100, 40), "white")
    ImageDraw.Draw(im).text((20, 8), "abc", fill="black")
    ImageDraw.Draw(im).line((10, 20, 90, 20), fill="black", width=3)
    im.info["strike"] = True
    plain = Image.new("RGB", (100, 40), "white")
    assert unet_boxes(FakeSeg(), [im, plain], grow=False) == [[(10, 18, 90, 22)], []]
    grown = unet_boxes(FakeSeg(), [im, plain], grow=True)
    assert grown[1] == [] and len(grown[0]) >= 1 and all(len(b) == 4 for b in grown[0])


def test_symbol_only_context_block():
    from scripts.run_pipeline_v5 import context_block_kyhieu, make_prompt
    ctx = {"chu_de": "PageRank", "de_bai": ["Tính r"], "ky_hieu": ["β: hệ số dịch chuyển", "r: điểm PageRank"]}
    block = context_block_kyhieu(ctx)
    assert "β: hệ số dịch chuyển; r: điểm PageRank" in block
    assert "Tính r" not in block and context_block_kyhieu({"chu_de": "x"}) == "" and context_block_kyhieu(None) == ""
    cfg = {"use_task_context": True, "context_prompt": "kyhieu", "prompts": {"A": "CHÉP"}}
    assert make_prompt("A", 2, cfg, ctx).startswith(block) and make_prompt("A", 2, cfg, ctx).endswith("CHÉP")


def test_every_model_spec_has_run_and_train_settings():
    assert {"qwen3_vl_8b", "lightonocr_3_1b"} <= MODELS.keys()
    for name, spec in MODELS.items():
        assert {"id", "lr", "batch", "train_bs"} <= spec.keys(), name


def test_lightonocr_hr_keeps_cells_at_native_size():
    """Bản _hr: trần cạnh dài là bội của 28 (mảnh 14 × gộp 2) và không nhỏ hơn ô cắt rộng nhất → ô không bị thu nhỏ."""
    from pathlib import Path
    from PIL import Image
    spec, base = MODELS["lightonocr_3_1b_hr"], MODELS["lightonocr_3_1b"]
    assert spec["max_edge"] % 28 == 0 and "max_edge" not in base and spec["id"] == base["id"]
    src = Path(__file__).resolve().parents[1] / "data/v8_final_inputs/dev.jsonl"
    if src.exists():
        rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines()[:40]]
        widest = max(max(Image.open(p).size) for r in rows for p in r["images"][1:])
        assert 1540 < widest <= spec["max_edge"]


def test_merge_cells_keeps_last_success_per_key(tmp_path):
    from tools.colab.ocr_bench import merge_cells, read_jsonl
    a, b = tmp_path / "shard0", tmp_path / "shard1"
    for d, rows in ((a, [{"key": "p1#0", "text": "x", "error": "oom"}, {"key": "p1#0", "text": "ok0", "error": None}]),
                    (b, [{"key": "p1#1", "text": "ok1", "error": None}, {"key": "p1#2", "text": "", "error": "oom"}])):
        d.mkdir()
        (d / "cells.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert merge_cells([a, b], tmp_path) == 3
    got = {r["key"]: r for r in read_jsonl(tmp_path / "cells.jsonl")}
    assert got["p1#0"]["text"] == "ok0" and got["p1#1"]["text"] == "ok1" and got["p1#2"]["error"] == "oom"


def test_eval_and_train_rows_from_disk(tmp_path):
    from tools.colab.ocr_bench import eval_rows, load_pages, train_rows
    (tmp_path / "data/ft_v8").mkdir(parents=True)
    (tmp_path / "data/gt_v3/final").mkdir(parents=True)
    for img in ROW["images"]:
        (tmp_path / img).write_bytes(b"")
    for split in ("train", "dev"):
        (tmp_path / f"data/ft_v8/{split}.jsonl").write_text(json.dumps(ROW) + "\n", encoding="utf-8")
    (tmp_path / "data/gt_v3/final/p1.json").write_text(json.dumps(PAGE), encoding="utf-8")
    rows, ids = eval_rows(tmp_path, "dev", load_pages(tmp_path), src="ft_v8")
    assert ids == ["p1"] and [r["idx"] for r in rows] == [0, 1, 2]
    assert len(train_rows(tmp_path, use_synth=False, use_ext=False)) == 3


def test_write_predictions_applies_stage5(tmp_path):
    from tools.colab.ocr_bench import read_jsonl, stage5_page
    rows = [{"key": "p1#0", "sid": "p1", "idx": 0, "text": "x = 1 <del>sai</del>", "error": None},
            {"key": "p1#1", "sid": "p1", "idx": 1, "text": "", "error": None}]
    (tmp_path / "cells.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert write_predictions(tmp_path, {"p1": PAGE}, ["p1"], {"p1": ("A", 3)}) == 1
    rec = read_jsonl(tmp_path / "predictions.jsonl")[0]
    assert "<del>" in rec["prediction_raw"] and "sai" not in rec["prediction"]
    assert rec["prediction"] == stage5_page(rec["prediction_raw"], "A", 3)


def test_corpus_metrics_perfect_and_diacritic_only():
    from tools.colab.ocr_bench import corpus_metrics
    page = {"cau": [{"so_cau": "1", "noi_dung": "Học sinh viết đúng"}]}
    assert corpus_metrics({"p": page}, {"p": "Câu 1: Học sinh viết đúng"}) == {
        "cer_norm": 0.0, "cer_norm_nd": 0.0, "des": 0.0, "wer_norm": 0.0, "cer_text": 0.0, "cer_math": 0.0}
    m = corpus_metrics({"p": page}, {"p": "Câu 1: Hoc sinh viet dung"})   # chỉ sai dấu
    assert m["cer_norm"] > 0 and m["cer_norm_nd"] == 0.0 and m["des"] == 100.0 and m["wer_norm"] > 0


def test_clean_strips_markdown_the_labels_never_use():
    assert clean("```markdown\n# **Câu 13**\n\n44\n```") == "44"
    assert clean("**Câu 13**\n\nDo cộng bằng `astype` trên") == "Do cộng bằng astype trên"
    assert clean("```markdown\n# **Câu 13**\n\n![signature]\n```") == ""


def test_clean_drops_printed_dot_leaders_but_keeps_short_ellipsis():
    assert clean("..........................\n\n..........") == ""
    assert clean("Kiểu 0,0000....") == "Kiểu 0,0000...."


def test_cap_pixels_only_shrinks_images_above_the_cap():
    from PIL import Image
    from tools.colab.ocr_bench import cap_pixels
    big, small = Image.new("RGB", (2310, 1060)), Image.new("RGB", (2310, 216))
    w, h = cap_pixels(big, 1_200_000).size
    assert w * h <= 1_200_000 and abs(w / h - 2310 / 1060) < 0.01
    assert cap_pixels(small, 1_200_000).size == (2310, 216) and cap_pixels(big, None).size == (2310, 1060)


def test_vllm_reader_gets_train_pixel_cap_and_gpu_share(tmp_path, monkeypatch):
    """Đọc bằng vLLM phải thu nhỏ ảnh như lúc train (max_px) và chỉ lấy phần VRAM được giao khi chạy cạnh lượt train;
    vLLM lỗi → trả False để bench_worker quay về HF."""
    import subprocess
    from tools.colab.ocr_bench import run_split_vllm
    seen = {}

    class Fake:
        def __init__(self, cmd, **kw):
            seen["cmd"], self.stdout = cmd, iter(["vllm lỗi giả\n"])

        def wait(self):
            return 1
    monkeypatch.setattr(subprocess, "Popen", Fake)
    rows = [{"sid": "lop01_bai01_0001", "idx": 0, "image": "a.png", "prompt": "p"}]
    ok = run_split_vllm("m", {}, rows, tmp_path / "out", str(tmp_path), lambda r: r["prompt"], log=lambda *_: None,
                        max_px=1_200_000, gpu_util=0.35)
    cmd = seen["cmd"]
    assert not ok and cmd[cmd.index("--max-px") + 1] == "1200000" and cmd[cmd.index("--gpu-util") + 1] == "0.350"


def test_report_cell_errors_classifies_each_cell():
    from scripts.report_ocr_bench import cell_errors
    page = {"cau": [{"so_cau": "1", "noi_dung": "Học sinh"}, {"so_cau": "2", "noi_dung": "đúng"},
                    {"so_cau": "3", "noi_dung": "x"}, {"so_cau": "4", "noi_dung": ""}]}
    rows = cell_errors(page, "Câu 1: Hoc sinh\nCâu 2: đúng\nCâu 3:\nCâu 4: bịa")
    assert [r["kind"] for r in rows] == ["diacritic", "ok", "empty", "hallucinated"]
    assert rows[0]["sub"] == 1 and rows[2]["del"] == 1 and rows[3]["ins"] > 0


def test_report_merges_margin_label_into_extended_cell():
    from scripts.report_ocr_bench import merge_margin
    page = {"cau": [{"so_cau": "11", "noi_dung": ""}, {"so_cau": "12", "noi_dung": "a"},
                    {"so_cau": None, "noi_dung": "b", "vung": "ngoai_khung"}]}
    merged, remap = merge_margin(page, {"mode": "crops", "n_crops": 2, "margin_extended_into": 1})
    assert [c["noi_dung"] for c in merged["cau"]] == ["", "a\nb"] and remap == {0: 0, 1: 1}
    assert merge_margin(page, {"mode": "crops", "n_crops": 2, "margin_extended_into": None}) is None
    assert merge_margin(page, {"mode": "tiles", "n_crops": 2, "margin_extended_into": 1}) is None
