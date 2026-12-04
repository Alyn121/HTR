import json

from scripts.finish_v5_experiment import status


def test_status_retains_success_after_failed_retry_and_partial_append(tmp_path):
    records = [{"sample_id": "one", "error": None}, {"sample_id": "one", "error": "later"},
               {"sample_id": "two", "error": "failed"}]
    text = "".join(json.dumps(r) + "\n" for r in records) + '{"sample_id":'
    (tmp_path / "predictions.jsonl").write_text(text, encoding="utf-8")
    assert status(tmp_path) == {"recorded": 2, "success": 1, "failed": 1}
