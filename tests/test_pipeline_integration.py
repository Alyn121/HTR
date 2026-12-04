import json
import sys
from unittest.mock import patch

import yaml

from scripts import run_pipeline_v5 as pipeline


def test_runner_keeps_labels_out_of_request_and_repairs_structure(tmp_path, monkeypatch):
    sid = "sample"
    (tmp_path / "data/baigiai/images/test").mkdir(parents=True)
    (tmp_path / "data/baigiai/labels/test").mkdir(parents=True)
    (tmp_path / "data/baigiai/metadata.csv").write_text("sample_id,content_type\nsample,phieu_A\n")
    (tmp_path / "data/baigiai/images/test/sample.png").write_bytes(b"test-image-only")
    secret_label = "REFERENCE_ONLY_MUST_NEVER_BE_SENT"
    (tmp_path / "data/baigiai/labels/test/sample.txt").write_text(secret_label)
    for name in ["scripts/run_pipeline_v5.py", "src/structure.py", "src/blocks.py", "src/tiling.py", "src/postprocess.py", "src/inference.py", "src/api_router.py"]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test_source")
    config = {"model": "fake-model", "output": "out", "workers": 1,
              "thinking_level": "high", "system_instruction": "Transcribe",
              "prompts": {"A": "Read the cells"}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    crops = []
    for i in range(5):
        path = tmp_path / f"crop{i}.png"
        path.write_bytes(b"crop-only")
        crops.append(path)
    expected = "\n".join(f"Câu {i}: x" for i in range(11, 16))
    requests = []
    class FakeClient:
        def __init__(self, cfg): pass
        def send(self, payload):
            requests.append(payload)
            return expected + "\n" + expected, {"error": None, "latency_ms": 2, "attempt_receipts": []}
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_pipeline_v5.py", "--config", "config.yaml"])
    with patch.object(pipeline, "BoundedClient", FakeClient), patch.object(pipeline, "crop_blocks", return_value=crops):
        assert pipeline.main() == 0
    assert secret_label.encode() not in requests[0]
    record = json.loads((tmp_path / "out/predictions.jsonl").read_text(encoding="utf-8"))
    assert record["prediction"] == expected
    assert record["raw_prediction"] == expected + "\n" + expected
    assert record["ground_truth"] == secret_label
    assert record["removed_blocks"] == 5
    assert record["expected_cells"] == 5
    assert json.loads((tmp_path / "out/completion.json").read_text(encoding="utf-8"))["success"] == 1

    # A later failure must not invalidate a successful cached answer.
    with (tmp_path / "out/predictions.jsonl").open("a") as stream:
        stream.write(json.dumps({"sample_id": sid, "error": "later_error"}) + "\n")
    with patch.object(pipeline, "BoundedClient", FakeClient):
        assert pipeline.main() == 0
    assert len(requests) == 1
