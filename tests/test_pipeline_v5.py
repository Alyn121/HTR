import json
import urllib.error
from unittest.mock import patch

import pytest
import yaml
from pathlib import Path

from scripts.run_pipeline_v5 import ensure_manifest, make_prompt, BoundedClient
from src.inference import _build_payload


def test_manifest_refuses_changed_configuration(tmp_path):
    path = tmp_path / "manifest.json"
    ensure_manifest(path, {"model": "one"})
    ensure_manifest(path, {"model": "one"})
    with pytest.raises(ValueError):
        ensure_manifest(path, {"model": "two"})
    assert json.loads(path.read_text()) == {"model": "one"}


def test_prompt_sets_count_and_full_page_role():
    prompt = make_prompt("B", 3, {"prompts": {"B": "read"}})
    assert "ĐÚNG 3" in prompt and "KHÔNG chép riêng ảnh 1" in prompt


CFG = {"prompts": {"A": "Chép lại phiếu A nguyên văn.", "B": "Chép lại phiếu B nguyên văn."}, "use_task_context": True}


def test_prompt_includes_context():
    ctx = {"de_bai": "Robot nhặt thẻ khóa rồi mở cửa.", "ky_hieu": ["w: trọng số (không phải omega)"]}
    p = make_prompt("A", 5, CFG, ctx)
    assert "Robot nhặt thẻ khóa" in p and "w: trọng số" in p
    assert p.index("Robot") < p.index(CFG["prompts"]["A"][:20])


def test_prompt_without_context_unchanged():
    assert make_prompt("A", 5, CFG, None) == make_prompt("A", 5, CFG)
    assert make_prompt("A", 5, CFG, {"de_bai": "", "ky_hieu": []}) == make_prompt("A", 5, CFG)


def test_prompt_context_partial():
    only_sym = make_prompt("A", 5, CFG, {"de_bai": "", "ky_hieu": ["w: trọng số"]})
    assert "Đề:" not in only_sym and "Ký hiệu: w: trọng số. " in only_sym
    only_de = make_prompt("A", 5, CFG, {"de_bai": "Robot", "ky_hieu": []})
    assert "Ký hiệu:" not in only_de and "Đề: Robot. " in only_de


class Slot:
    key = "secret"
    name = "key_name"


class FakeRouter:
    slots = [Slot()]
    def ready(self, *args): return True
    def take(self, *args): pass
    def report_success(self, *args): pass
    def cooldown_key(self, *args): pass


def client():
    # Do not load real credentials during unit tests.
    with patch("scripts.run_pipeline_v5.APIKeyRouter", return_value=FakeRouter()):
        return BoundedClient({"rpm_per_key": 5, "model": "test", "page_timeout": 10,
                              "max_attempts": 3, "request_timeout": 2})


def test_network_failure_is_bounded_and_does_not_log_secret():
    with patch("scripts.run_pipeline_v5._post", side_effect=urllib.error.URLError("url?key=secret")) as send:
        text, meta = client().send(b"{}")
    assert not text and meta["error"] == "URLError"
    assert send.call_count == 3
    assert "secret" not in json.dumps(meta)


def test_success_records_billable_thinking_tokens():
    response = {"candidates": [{"content": {"parts": [{"text": "Câu 11: x"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 4, "thoughtsTokenCount": 5}}
    with patch("scripts.run_pipeline_v5._post", return_value=response):
        text, meta = client().send(b"{}")
    assert text == "Câu 11: x"
    assert meta["output_tokens"] == 9 and meta["thought_tokens"] == 5
    assert len(meta["attempt_receipts"]) == 1


def test_payload_generation_config():
    p = json.loads(_build_payload(b"x", "image/jpeg", "p", "low", None, temperature=0.0, media_resolution="high"))
    gc = p["generationConfig"]
    assert gc["temperature"] == 0.0
    assert gc["mediaResolution"] == "MEDIA_RESOLUTION_HIGH"
    assert gc["thinkingConfig"] == {"thinkingLevel": "low"}
    assert "generationConfig" not in json.loads(_build_payload(b"x", "image/jpeg", "p", None, None))
    with pytest.raises(ValueError):
        _build_payload(b"x", "image/jpeg", "p", None, None, media_resolution="ultra")


ROOT = Path(__file__).resolve().parents[1]


def test_prompt_v6_required_strings():
    cfg = yaml.safe_load((ROOT / "config_baigiai_v6.yaml").read_text(encoding="utf-8"))
    A, B = cfg["prompts"]["A"], cfg["prompts"]["B"]
    assert "<del>" in A and "<del>" in B
    assert "[BLANK]" in A and "[BLANK]" in B
    assert "số viết tay" in A
    assert "số in sẵn" not in A
    assert "gtrị" in cfg["system_instruction"]


def test_prompt_v6_keeps_v5_keys():
    v5 = yaml.safe_load((ROOT / "config_baigiai_v5.yaml").read_text(encoding="utf-8"))
    v6 = yaml.safe_load((ROOT / "config_baigiai_v6.yaml").read_text(encoding="utf-8"))
    assert set(v6) == set(v5) | {"temperature", "media_resolution", "use_task_context"}


def _run_prepare(monkeypatch, capsys, tmp_path, ids):
    from scripts.run_pipeline_v5 import main
    f = tmp_path / "ids.txt"
    f.write_text("\n".join(ids) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["run", "--config", "config_baigiai_v6.yaml", "--ids", str(f),
                                     "--out", str(out), "--prepare-only"])
    assert main() == 0
    return json.loads((out / "manifest.json").read_text(encoding="utf-8")), capsys.readouterr().out


def test_ids_filter_and_manifest_hash(monkeypatch, capsys, tmp_path):
    import hashlib
    ids = Path("data/baigiai/dev_ids.txt").read_text(encoding="utf-8").split()[:2]
    manifest, out = _run_prepare(monkeypatch, capsys, tmp_path, ids)
    assert "scheduled=2;" in out
    assert manifest["ids_sha256"] == hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
    assert len(manifest["config_sha256"]) == 64


def test_manifest_without_ids_keeps_legacy_keys(monkeypatch, capsys, tmp_path):
    from scripts.run_pipeline_v5 import main
    monkeypatch.setattr("sys.argv", ["run", "--out", str(tmp_path / "o"), "--limit", "1", "--prepare-only"])
    main()
    m = json.loads((tmp_path / "o" / "manifest.json").read_text(encoding="utf-8"))
    assert "ids_sha256" not in m and "config_sha256" not in m


def test_variant_from_config():
    from scripts.run_pipeline_v5 import variant_of
    assert variant_of({}, Path("config_baigiai_v5.yaml")) == "v5"
    assert variant_of({}, Path("config_baigiai_v6.yaml")) == "v6"
    assert variant_of({"variant": "x"}, Path("config_baigiai_v6.yaml")) == "x"


def test_markup_fields_from_raw():
    from scripts.run_pipeline_v5 import markup_fields
    raw = "Câu 1: <del>sai</del> đúng\nCâu 2: [BLANK]"
    m = markup_fields(raw, {"error": None})["markup"]
    assert m["deleted"] == ["sai"] and m["blank_cells"] == 1 and m["unclosed_del"] == 0
    assert markup_fields("", {"error": "HTTP_500"}) == {}


def test_context_only_applied_when_cfg_opts_in():
    ctx = {"de_bai": "Robot nhặt thẻ", "ky_hieu": ["w: trọng số"]}
    v5 = {"prompts": CFG["prompts"]}
    assert make_prompt("A", 5, v5, ctx) == make_prompt("A", 5, v5)
    assert make_prompt("A", 5, {**v5, "use_task_context": False}, ctx) == make_prompt("A", 5, v5)
    assert "Robot nhặt thẻ" in make_prompt("A", 5, CFG, ctx)
    v6 = yaml.safe_load((ROOT / "config_baigiai_v6.yaml").read_text(encoding="utf-8"))
    assert v6["use_task_context"] is True and "Robot" in make_prompt("A", 5, v6, ctx)


def test_prompt_de_bai_trailing_period_not_doubled():
    p = make_prompt("A", 5, CFG, {"de_bai": "Robot nhặt thẻ.  ", "ky_hieu": []})
    assert "Đề: Robot nhặt thẻ. " in p and ".." not in p


KEYS = {"lop01/bai01", "lop01/bai02"}


def _ctx(tmp_path, text):
    from scripts.run_pipeline_v5 import load_task_context
    f = tmp_path / "ctx.yaml"
    f.write_text(text, encoding="utf-8")
    return load_task_context(f, KEYS)


@pytest.mark.parametrize("text", [
    "lop09/bai01: {de_bai: x, ky_hieu: []}",
    "lop01/bai01: just text",
    "lop01/bai01: {de_bai: 5, ky_hieu: []}",
    "lop01/bai01: {de_bai: x, ky_hieu: abc}",
    "lop01/bai01: {de_bai: x, ky_hieu: [1, 2]}",
    "- a\n- b",
])
def test_task_context_rejects_malformed(tmp_path, text):
    with pytest.raises(ValueError):
        _ctx(tmp_path, text)


def test_task_context_valid_missing_and_shipped(tmp_path):
    import csv
    from scripts.run_pipeline_v5 import load_task_context
    assert _ctx(tmp_path, "lop01/bai01: {de_bai: x, ky_hieu: [a]}\nlop01/bai02: {}")["lop01/bai01"]["de_bai"] == "x"
    assert load_task_context(tmp_path / "nope.yaml", KEYS) == {}
    rows = csv.DictReader((ROOT / "data/baigiai/metadata.csv").open(encoding="utf-8"))
    keys = {"/".join(r["sample_id"].split("_")[:2]) for r in rows}
    assert load_task_context(ROOT / "data/baigiai/task_context.yaml", keys)


def test_context_v1_file_valid_and_has_no_known_answers():
    from scripts.run_pipeline_v5 import load_task_context
    p = Path("data/task_context_v1.yaml")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    ctx = load_task_context(p, set(raw))
    assert len(ctx) == 13 and all(v["chu_de"] and v["de_bai"] and v["ky_hieu"] for v in ctx.values())
    text = p.read_text(encoding="utf-8")
    for ans in ("3150", "9216", "-36", "2,25", "16/5", "1/5", "28 - 10"):   # đáp án sinh viên hay ghi: không được lộ
        assert ans not in text, ans


def test_prompt_v2_frames_student_work_rules_and_steps():
    ctx = {"chu_de": "PageRank", "de_bai": ["Tính r_A"], "ky_hieu": ["β: hệ số"]}
    cfg = {"use_task_context": True, "context_prompt": "v2", "prompts": {"A": "BODY"}}
    p = make_prompt("A", 2, cfg, ctx)
    assert p.startswith("Bối cảnh: đây là bài làm viết tay của sinh viên") and "PageRank" in p and "(1) Tính r_A." in p
    assert "KHÔNG chép lại đề" in p and "B3" in p and p.endswith("BODY")
    assert make_prompt("A", 2, cfg, None).startswith("Ảnh 1")          # không bối cảnh: chỉ phần cũ
    v1 = make_prompt("A", 2, {"use_task_context": True, "prompts": {"A": "BODY"}}, ctx)   # v1: bỏ de_bai dạng list
    assert "Đề:" not in v1 and "Ký hiệu: β: hệ số" in v1
