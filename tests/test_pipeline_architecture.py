"""Kiểm thử toàn diện cho kiến trúc Pipeline OCR mô-đun (`src/pipeline/`) và gỡ phụ thuộc ngược."""

from __future__ import annotations

import ast
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageDraw

from src.pipeline import (
    BBox,
    DocumentIR,
    ExamSheetExporter,
    FullPageLayout,
    GroundedJsonExporter,
    HybridOCRPipeline,
    MarkdownExporter,
    MultiscaleTileLayout,
    OpenAICompatBackend,
    PageIR,
    PlainTextExporter,
    Region,
    RegionType,
    RuledGridLayout,
    VLMRequest,
    VLMResponse,
    VlmAutoLayout,
    crop_regions,
    extract_region_signals,
    render_som_2d,
    sort_reading_order,
)
from src.pipeline import cli


class _FakeBackend:
    name = "fake-vlm"

    def __init__(self, replies: list[str] | None = None, error: str | None = None) -> None:
        self.replies = list(replies or [])
        self.error = error
        self.requests: list[VLMRequest] = []

    def generate(self, request: VLMRequest) -> VLMResponse:
        self.requests.append(request)
        if self.error:
            return VLMResponse(text="", error=self.error)
        text = self.replies.pop(0) if self.replies else ""
        return VLMResponse(text=text, prompt_tokens=12, output_tokens=8)


def _make_ruled_sheet(path: Path) -> Path:
    im = Image.new("RGB", (1200, 900), (250, 250, 250))
    d = ImageDraw.Draw(im)
    # 4 đường kẻ ngang tạo 3 ô rõ ràng
    for y in (120, 340, 560, 780):
        d.line((15, y, 1180, y), fill=(25, 25, 25), width=4)
    # Vạch dọc cột nhãn ở sát lề trái (x=10) để kiểm chứng ô trống không dính vạch dọc
    d.line((10, 120, 10, 780), fill=(25, 25, 25), width=3)
    # Viết chữ giả ở ô 1 và ô 3, để trống ô 2
    for x in range(150, 520, 22):
        d.line((x, 200, x + 8, 245), fill=(20, 20, 90), width=3)
        d.line((x, 640, x + 8, 685), fill=(20, 20, 90), width=3)
    # Nét gạch ngang qua chữ ở ô 3
    d.line((140, 662, 480, 664), fill=(20, 20, 90), width=5)
    im.save(path)
    return path


def test_src_has_zero_reverse_imports_from_scripts():
    root = Path(__file__).resolve().parents[1]
    offenders: list[str] = []
    for py_file in (root / "src").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "scripts" or alias.name.startswith("scripts."):
                        offenders.append(f"{py_file}: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "scripts" or node.module.startswith("scripts."):
                    offenders.append(f"{py_file}: {node.module}")
    assert offenders == []


def test_math_canon_and_multiref_parity():
    from scripts.evaluate_gt_v2 import minimum_variant_edit as script_mve
    from scripts.migrate_labels_v3 import balanced as script_balanced
    from src.math_canon import balanced, content_key, wrap_math
    from src.multiref import minimum_variant_edit

    assert balanced("{a + b}") and not balanced("{a + b")
    assert script_balanced is balanced
    assert script_mve is minimum_variant_edit
    assert content_key("$x^2$") == content_key("$x^{2}$")
    import collections

    stats = collections.Counter()
    flags = []
    wrapped = wrap_math("Ta có x + 1 = 2.", stats, flags)
    assert "$x + 1 = 2$" in wrapped
    assert minimum_variant_edit([["a", "b"], [" x"]], "b x") == 0


def test_bbox_and_ir_roundtrip():
    b = BBox.from_norm_1000([100, 200, 500, 800], 1000, 500)
    assert b == BBox(100, 100, 500, 400)
    assert b.to_norm_1000(1000, 500) == [100, 200, 500, 800]
    padded = b.pad(200, 200, 1000, 500)
    assert padded == BBox(0, 0, 700, 500)

    page = PageIR(
        page_id="p1",
        image_path=Path("p1.png"),
        width=1000,
        height=500,
        layout_strategy="full",
        regions=[Region(region_id="r0", region_type=RegionType.TEXT, bbox=b, clean_text="ok")],
    )
    doc = DocumentIR(doc_id="d1", pages=[page]).to_dict()
    assert doc["doc_id"] == "d1"
    assert doc["pages"][0]["regions"][0]["bbox_norm_1000"] == [100, 200, 500, 800]


def test_xy_cut_reading_order_two_columns_and_margin():
    regions = [
        Region(region_id="m", region_type=RegionType.MARGIN_NOTE, bbox=BBox(10, 820, 500, 880)),
        Region(region_id="r_bot", region_type=RegionType.PARAGRAPH, bbox=BBox(550, 400, 950, 600)),
        Region(region_id="l_bot", region_type=RegionType.PARAGRAPH, bbox=BBox(50, 420, 450, 620)),
        Region(region_id="hdr", region_type=RegionType.TITLE, bbox=BBox(50, 20, 950, 100)),
        Region(region_id="r_top", region_type=RegionType.PARAGRAPH, bbox=BBox(550, 150, 950, 350)),
        Region(region_id="l_top", region_type=RegionType.PARAGRAPH, bbox=BBox(50, 150, 450, 350)),
    ]
    ordered = sort_reading_order(regions)
    assert [r.region_id for r in ordered] == ["hdr", "l_top", "l_bot", "r_top", "r_bot", "m"]
    assert [r.reading_order for r in ordered] == [0, 1, 2, 3, 4, 5]


def test_layout_strategies_and_vlm_auto_fallback(tmp_path):
    img_path = _make_ruled_sheet(tmp_path / "sheet.png")
    with Image.open(img_path) as im:
        full = FullPageLayout().detect(im, img_path)
        assert len(full) == 1 and full[0].region_type == RegionType.PAGE

        tiles = MultiscaleTileLayout(n_tiles=3, overlap_ratio=0.1).detect(im, img_path)
        assert len(tiles) == 3 and all(r.region_type == RegionType.TILE for r in tiles)

        grid = RuledGridLayout(kind="A", include_margin=False).detect(im, img_path)
        assert len(grid) == 3 and all(r.region_type == RegionType.EXAM_CELL for r in grid)

        crops = crop_regions(im, grid, out_dir=tmp_path / "crops")
        assert len(crops) == 3 and all((tmp_path / "crops" / f"c{i}.png").is_file() for i in range(3))

        # VlmAutoLayout parse JSON hợp lệ
        ok_json = '```json\n[{"type": "title", "bbox": [50, 20, 950, 120]}, {"type": "table", "bbox": [50, 150, 950, 700]}]\n```'
        auto_ok = VlmAutoLayout(backend=_FakeBackend([ok_json])).detect(im, img_path)
        assert [r.region_type for r in auto_ok] == [RegionType.TITLE, RegionType.TABLE]

        # Fallback về FullPageLayout khi JSON lỗi
        auto_bad = VlmAutoLayout(backend=_FakeBackend(["not-json"])).detect(im, img_path)
        assert len(auto_bad) == 1 and auto_bad[0].region_type == RegionType.PAGE


def test_signals_and_render_som_2d_do_not_mutate_input(tmp_path):
    img_path = _make_ruled_sheet(tmp_path / "sheet.png")
    with Image.open(img_path) as im:
        blank_crop = im.crop((100, 360, 1100, 540))
        _, sig_blank = extract_region_signals(blank_crop, strike_mode="off")
        assert sig_blank["blank_candidate"] is True

        struck_crop = im.crop((100, 580, 1100, 760))
        proc_crop, sig_struck = extract_region_signals(struck_crop, strike_mode="erase")
        assert proc_crop.size == struck_crop.size
        assert "ink_pixels" in sig_struck

        regions = [
            Region(region_id="r0", region_type=RegionType.FORM_FIELD, bbox=BBox(40, 40, 500, 200)),
            Region(region_id="r1", region_type=RegionType.MARGIN_NOTE, bbox=BBox(40, 790, 600, 880)),
        ]
        vis = render_som_2d(im, regions, draw_boxes=True)
        assert vis.size == im.size and vis is not im


def test_openai_compat_backend_local_server():
    captured: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            captured.append(json.loads(self.rfile.read(length).decode("utf-8")))
            resp = {
                "choices": [{"message": {"content": "Xin chào"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 3},
            }
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        port = srv.server_address[1]
        backend = OpenAICompatBackend(base_url=f"http://127.0.0.1:{port}/v1", model="gemma-4-31b-it")
        res = backend.generate(VLMRequest(images=[(b"fakejpeg", "image/jpeg")], prompt="Đọc ảnh"))
        assert res.error is None
        assert res.text == "Xin chào"
        assert res.prompt_tokens == 15 and res.output_tokens == 3
        assert captured[0]["messages"][0]["content"][0]["type"] == "image_url"
    finally:
        srv.shutdown()
        srv.server_close()


def test_hybrid_pipeline_modes_and_exporters(tmp_path):
    img_path = _make_ruled_sheet(tmp_path / "sheet.png")

    # 1. layout_only (0 lần gọi VLM)
    backend0 = _FakeBackend()
    pipe0 = HybridOCRPipeline(layout=RuledGridLayout(include_margin=False), backend=backend0, read_mode="layout_only")
    page0 = pipe0.process_page(img_path)
    assert len(page0.regions) == 3 and len(backend0.requests) == 0

    # 2. per_region + signals (ô 2 trống được bỏ qua, chỉ gọi VLM 2 lần cho ô 1 và ô 3)
    backend_pr = _FakeBackend(["x = 1", "<del>sai</del> x = 2"])
    pipe_pr = HybridOCRPipeline(
        layout=RuledGridLayout(include_margin=False),
        backend=backend_pr,
        exporter=ExamSheetExporter(),
        read_mode="per_region",
        enable_signals=True,
        postprocess_mode="exam",
    )
    page_pr = pipe_pr.process_page(img_path)
    assert len(backend_pr.requests) == 2
    assert "skipped_blank" in page_pr.regions[1].audit_flags
    assert "Câu 1: $x = 1$" in page_pr.clean_page_text
    assert "Câu 2: [BLANK]" in page_pr.clean_page_text
    assert "Câu 3: $x = 2$" in page_pr.clean_page_text
    assert page_pr.regions[2].deleted_spans == ["sai"]

    # 3. hybrid mode (1 lần gọi VLM duy nhất, tách lại từng vùng [#1], [#3])
    backend_hy = _FakeBackend(["[#1]\nĐoạn một\n[#3]\nĐoạn ba"])
    pipe_hy = HybridOCRPipeline(
        layout=RuledGridLayout(include_margin=False),
        backend=backend_hy,
        exporter=MarkdownExporter(),
        read_mode="hybrid",
        enable_signals=True,
    )
    page_hy = pipe_hy.process_page(img_path)
    assert len(backend_hy.requests) == 1
    assert page_hy.regions[0].clean_text == "Đoạn một"
    assert page_hy.regions[2].clean_text == "Đoạn ba"

    # 4. PlainText & GroundedJson exporters
    doc = DocumentIR(doc_id="d", pages=[page_hy])
    assert "Đoạn một" in PlainTextExporter().export(doc)
    parsed_json = json.loads(GroundedJsonExporter().export(doc))
    assert parsed_json["doc_id"] == "d" and len(parsed_json["pages"][0]["regions"]) == 3


def test_cli_info_and_offline_layout(tmp_path):
    assert cli.main(["info"]) == 0

    img_path = _make_ruled_sheet(tmp_path / "sheet.png")
    vis_path = tmp_path / "vis.png"
    json_path = tmp_path / "layout.json"
    rc = cli.main(
        [
            "layout",
            str(img_path),
            "--strategy",
            "grid",
            "--signals",
            "--save-vis",
            str(vis_path),
            "--save-json",
            str(json_path),
        ]
    )
    assert rc == 0
    assert vis_path.is_file() and json_path.is_file()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(data["regions"]) == 3
