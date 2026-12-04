import json
import sys

import pytest

from tools.colab import colab_runner as cr


def test_copy_tree_skips_crops_and_is_incremental(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "run" / "tiles").mkdir(parents=True)
    (src / "run" / "predictions.jsonl").write_text("a\n", encoding="utf-8")
    (src / "run" / "tiles" / "x.png").write_bytes(b"img")
    assert cr.copy_tree(src, dst) == 1
    assert not (dst / "run" / "tiles").exists()
    assert cr.copy_tree(src, dst) == 0
    (src / "run" / "predictions.jsonl").write_text("a\nb\n", encoding="utf-8")
    assert cr.copy_tree(src, dst) == 1 and (dst / "run" / "predictions.jsonl").read_text(encoding="utf-8") == "a\nb\n"


def test_restore_uses_sync_zip_when_drive_folder_missing(tmp_path, monkeypatch):
    # Drive không hiện thư mục đích → Syncer ghi <cha>/<tên>.sync.zip; chạy lại phải lấy được kết quả từ zip đó
    import shutil as sh
    cr.setup(tmp_path / "logs")
    local, drive_parent = tmp_path / "local", tmp_path / "drive"
    drive_parent.mkdir()
    (local / "run1453").mkdir(parents=True)
    (local / "run1453" / "predictions.jsonl").write_text("a\nb\n", encoding="utf-8")
    s = cr.Syncer(local, drive_parent / "RUN", interval=3600)
    sh.rmtree(drive_parent / "RUN")                      # mô phỏng Drive không hiện thư mục vừa tạo
    real_is_dir = cr.Path.is_dir
    monkeypatch.setattr(cr.Path, "is_dir", lambda self: self != drive_parent / "RUN" and real_is_dir(self))
    s.sync_now()
    monkeypatch.undo()
    assert (drive_parent / "RUN.sync.zip").is_file()
    fresh = tmp_path / "fresh"                           # runtime mới: local trống
    assert cr.restore(drive_parent / "RUN", fresh) >= 1
    assert (fresh / "run1453" / "predictions.jsonl").read_text(encoding="utf-8") == "a\nb\n"
    (fresh / "run1453" / "predictions.jsonl").write_text("a\nb\nc\n", encoding="utf-8")
    cr.restore(drive_parent / "RUN", fresh)              # bản local dài hơn (mới hơn) không bị zip cũ ghi đè
    assert (fresh / "run1453" / "predictions.jsonl").read_text(encoding="utf-8") == "a\nb\nc\n"
    # lần đồng bộ thứ 2: bản cũ thành .prev; nếu bản mới bị ngắt khi ghi (hỏng) thì vẫn khôi phục từ .prev
    monkeypatch.setattr(cr.Path, "is_dir", lambda self: self != drive_parent / "RUN" and real_is_dir(self))
    s.sync_now()
    monkeypatch.undo()
    assert (drive_parent / "RUN.sync.prev.zip").is_file() and not (drive_parent / "RUN.sync.zip.part").exists()
    (drive_parent / "RUN.sync.zip").write_bytes(b"PK\x03\x04 hong")
    again = tmp_path / "again"
    assert cr.restore(drive_parent / "RUN", again) >= 1
    assert (again / "run1453" / "predictions.jsonl").read_text(encoding="utf-8") == "a\nb\n"


def test_status_latest_ok_wins_and_counts_errors(tmp_path):
    rows = [{"sample_id": "p1", "error": "HTTP_500"}, {"sample_id": "p1", "error": None},
            {"sample_id": "p2", "error": "URLError"}, {"sample_id": "p3", "error": None}]
    (tmp_path / "predictions.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n{dở", encoding="utf-8")
    st = cr.status(tmp_path)
    assert (st["pages"], st["ok"], st["failed"]) == (3, 2, 1)
    assert st["errors"] == {"URLError": 1} and st["failed_examples"] == ["p2"]


def test_stage_logs_fail_with_traceback(tmp_path):
    log = cr.setup(tmp_path)
    with cr.stage("ok"):
        pass
    with pytest.raises(ValueError):
        with cr.stage("hỏng"):
            raise ValueError("vllm chết")
    text = log.read_text(encoding="utf-8")
    assert "[OK] ok" in text and "[FAIL] hỏng" in text and "vllm chết" in text and "Traceback" in text


def test_syncer_writes_status_and_run_logged(tmp_path):
    cr.setup(tmp_path / "logs")
    local, remote = tmp_path / "local", tmp_path / "remote"
    (local / "r1").mkdir(parents=True)
    (local / "r1" / "predictions.jsonl").write_text(json.dumps({"sample_id": "a", "error": None}) + "\n", encoding="utf-8")
    cr.Syncer(local, remote, interval=3600).sync_now()
    assert json.loads((remote / "r1" / "status.json").read_text(encoding="utf-8"))["ok"] == 1
    code = cr.run_logged([sys.executable, "-c", "print('xin chào'); raise SystemExit(3)"], tmp_path / "run.log")
    assert code == 3 and "xin chào" in (tmp_path / "run.log").read_text(encoding="utf-8")
