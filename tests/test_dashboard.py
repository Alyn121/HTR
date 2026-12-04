import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from dashboard import data
from dashboard.server import App, make_server
from scripts.evaluate_gt_v2 import load_frozen_gt
from scripts.revise_baigiai_gt import render

ROOT = Path(__file__).resolve().parents[1]


# --- giám sát: summarize / next_try (ported từ self-test của scripts/progress_dashboard.py) ---
def test_summarize_and_next_try():
    rows = [{"sample_id": "a", "error": "HTTP_429"}, {"sample_id": "b", "error": None},
            {"sample_id": "a", "error": None}, {"sample_id": "c", "error": "HTTP_429"}]
    s = data.summarize(rows, 4, 2)
    assert (s["ok"], s["pending"], s["errors"], s["pass_ok"], s["pass_429"]) == (2, 2, {"HTTP_429": 1}, 1, 1)
    assert data.next_try(s, 100.0, 200.0) == 100.0 + data.COOLDOWN_MIN * 60   # 50% 429 -> chờ
    assert data.next_try(data.summarize(rows[:3], 4, 3), 100.0, 200.0) == 200.0  # có tiến triển -> chạy ngay
    assert data.next_try(data.summarize(rows, 2, 0) | {"pending": 0}, 0, 0) is None


def test_entrypoint_keeps_old_api():
    from scripts import progress_dashboard as pd
    assert pd.summarize is data.summarize and pd.next_try is data.next_try
    pd._selftest()


def test_load_run_tolerates_partial_line_and_counts_errors(tmp_path):
    p = tmp_path / "predictions.jsonl"
    p.write_text('{"sample_id":"a","error":"HTTP_429"}\n{"sample_id":"a","error":null,"prediction":"x"}\n'
                 '{"sample_id":"b","error":"TimeoutError"}\n{"sample_id":"c","err', encoding="utf-8")
    r = data.load_run(p)
    assert [x["sample_id"] for x in r["rows"]] == ["a", "a", "b"]
    assert r["latest"]["a"]["prediction"] == "x" and r["latest"]["b"]["error"] == "TimeoutError"
    assert r["err_counts"] == {"429": 1, "timeout": 1}
    assert data.load_run(tmp_path / "missing.jsonl")["rows"] == []


# --- lịch sử ---
def test_history_roundtrip_and_buckets(tmp_path):
    p = tmp_path / "h.jsonl"
    data.append_history(p, 1000.0, "m1", 5, {"429": 2})
    data.append_history(p, 1060.0, "m1", 6, {"429": 5, "503": 1})
    data.append_history(p, 1120.0, "m1", 6, {"429": 4})  # giảm (file bị ghi lại) -> delta kẹp về 0
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"ts": 1180, "mod')  # dòng ghi dở
    rec = data.read_history(p)
    assert [r["ok"] for r in rec] == [5, 6, 6] and rec[1]["errors"] == {"429": 5, "503": 1}
    b = data.bucket_history(rec)
    assert b["series"]["m1"] == [[1000.0, 5], [1060.0, 6], [1120.0, 6]]
    assert [e["d"] for e in b["errors"]] == [{"429": 3, "503": 1}, {}]
    assert data.bucket_history([])["models"] == []


# --- chỉ số trên tập tổng hợp 2 trang ---
@pytest.fixture(scope="module")
def pages():
    return load_frozen_gt(ROOT / "data/baigiai_gt_v2")[0]


def test_metrics_perfect_prediction_paired_baseline_and_dev_split(pages):
    sids = [s for s, p in pages.items() if any((c.get("noi_dung") or "").strip() for c in p["cau"])][:2]
    perfect = {s: render(pages[s]) for s in sids}
    m = data.Metrics({s: pages[s] for s in sids}, dev={sids[0]})
    res = m.run("t", perfect, {s: "" for s in sids})  # baseline rỗng trên cùng 2 trang
    assert res["pages"] == 2 and res["page_cer"] == {sids[0]: 0, sids[1]: 0}
    assert {k: v["pages"] for k, v in res["scopes"].items()} == {"all": 2, "dev": 1, "nondev": 1}
    allp = res["scopes"]["all"]
    for k in ("whole_page", "content_verbatim"):
        assert allp["model"][k]["cer_pct"] == 0 and allp["model"][k]["reference_chars"] > 0
        assert allp["baseline"][k]["cer_pct"] == 100       # rỗng -> xóa hết ref
        assert allp["baseline"][k]["reference_chars"] == allp["model"][k]["reference_chars"]  # cùng tập trang
    assert allp["model"]["content_semantic"]["cer_pct"] == 0
    assert allp["delta"] == {}                             # < 20 trang: không bootstrap
    assert allp["errors"]["model"] == {}                   # dự đoán hoàn hảo không có lỗi
    assert sum(n for n, _ in allp["errors"]["baseline"].values()) > 0
    assert m.run("t", perfect, {s: "" for s in sids})["scopes"]["dev"]["pages"] == 1  # cache: chạy lại vẫn đúng


def test_bootstrap_paired_is_deterministic_and_signed():
    em, rm = [0] * 25, [100] * 25
    eb = [10] * 25
    a = data.Metrics._bootstrap(em, rm, eb, rm)
    assert a == data.Metrics._bootstrap(em, rm, eb, rm)
    assert a["delta"] == -10 and a["hi"] < 0
    z = data.Metrics._bootstrap(eb, rm, eb, rm)
    assert z["delta"] == 0 and z["lo"] == z["hi"] == 0


def test_page_detail_cells_and_gt_segments(pages):
    segs = data.gt_segments({"noi_dung": "abc def abc", "khong_chac": [{"doan": "def", "phuong_an_khac": ["dep"]}]})
    assert [t for t, _ in segs] == ["abc ", "def", " abc"] and segs[1][1]["alts"] == ["dep"]
    assert data.word_diff("a b", "a c") == [["equal", ["a"], ["a"]], ["replace", ["b"], ["c"]]]


# --- file tĩnh / whitelist ---
@pytest.mark.parametrize("sid", ["..%2F..%2Fconfig", "../config", "lop01_bai01_0001/../../x", "", "nope", None])
def test_img_rejects_unknown_or_traversal(sid):
    assert data.img_path(sid) is None


def test_img_accepts_known_sid():
    sid = data.metadata()[0][0]
    assert data.img_path(sid) == data.IMG_DIR / f"{sid}.png"


@pytest.mark.parametrize("path", ["/config.yaml", "/data/baigiai/metadata.csv", "/adjudication/../x", "/baigiai_dl_v1/images/../../config.yaml",
                                  "/baigiai_dl_v1/images/x/y.jpg", "/baigiai/images/test/not_a_sid.png", "/baigiai/images/test/..%2Fx.png",
                                  "/baigiai_dl_v1/images/a.html"])
def test_adjudication_whitelist_rejects_other_paths(path):
    assert data.adjudication_asset(path) is None


def test_adjudication_whitelist_accepts_page_and_images():
    assert data.adjudication_asset("/adjudication") == data.ADJ_HTML
    crop = next(data.CROP_DIR.glob("*.jpg"))
    assert data.adjudication_asset("/baigiai_dl_v1/images/" + crop.name) == crop
    sid = data.metadata()[0][0]
    assert data.adjudication_asset(f"/baigiai/images/test/{sid}.png") == data.IMG_DIR / f"{sid}.png"


# --- server smoke (cổng ngẫu nhiên, không chạy luồng nền => không ghi lịch sử, không chạy OCR) ---
@pytest.fixture(scope="module")
def base_url():
    srv = make_server(0, App(auto=False))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _get(url):
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


def test_server_smoke(base_url):
    code, body = _get(base_url + "/")
    assert code == 200 and "Giám sát OCR" in body.decode("utf-8")
    code, body = _get(base_url + "/api/progress")
    d = json.loads(body)
    assert code == 200 and len(d["runs"]) == len(data.RUNS) and d["overview"]["expected_total"] == len(data.RUNS) * d["runs"][0]["expected"]
    assert _get(base_url + "/api/metrics")[0] == 200
    assert _get(base_url + "/api/gt")[0] == 200
    assert _get(base_url + "/static/app.js")[0] == 200


def test_server_blocks_traversal(base_url):
    for path in ["/img/..%2F..%2Fconfig.yaml", "/img/nope", "/api/page/..%2Fx", "/api/nope", "/data/baigiai/metadata.csv",
                 "/baigiai_dl_v1/images/..%2F..%2Fconfig.yaml", "/static/../scripts/progress_dashboard.py"]:
        assert _get(base_url + path)[0] == 404, path
    sid = data.metadata()[0][0]
    assert _get(f"{base_url}/img/{sid}")[0] == 200


# --- Monitor.status(): đường duy nhất có thể khởi chạy OCR ---
class _Alive:
    def poll(self):
        return None


def _make_run(root, name, ok, n429, age, pass_n):
    import os
    import time
    d = root / "out" / name
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"sample_id": f"lop01_bai01_{i:04d}", "error": None, "prediction": "x"} for i in range(ok)]
    rows += [{"sample_id": f"lop01_bai01_{9 - i:04d}", "error": "HTTP_429"} for i in range(n429)]
    p = d / "predictions.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    t = time.time() - age
    os.utime(p, (t, t))
    (d / "invocations.jsonl").write_text(json.dumps({"pending_ids": list(range(pass_n))}), encoding="utf-8")
    return (f"m_{name}", f"cfg_{name}.yaml", f"out/{name}", f"log_{name}.txt")


@pytest.fixture
def mon_env(tmp_path, monkeypatch):
    (tmp_path / "meta.csv").write_text("sample_id,content_type\n" + "\n".join(f"lop01_bai01_{i:04d},phieu_a" for i in range(10)), encoding="utf-8")
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "METADATA", tmp_path / "meta.csv")
    monkeypatch.setattr(data, "_meta_cache", {})
    return tmp_path


def _launches(mon_env, runs, procs=None):
    mon = data.Monitor(True, runs=runs)
    calls = []
    mon.launch = lambda *a: calls.append(a)
    mon.procs.update(procs or {})
    st = mon.status()
    return calls, {r["name"]: r["state"] for r in st["runs"]}


def test_supervisor_launches_only_idle_runs(mon_env):
    cooldown = data.COOLDOWN_MIN * 60
    idle = _make_run(mon_env, "idle", ok=3, n429=0, age=4000, pass_n=2)           # có tiến triển, im lặng lâu -> chạy lại
    calls, states = _launches(mon_env, [idle])
    assert states == {"m_idle": "running"} and calls == [idle]                    # launch đúng cfg/out/log của run đó

    assert _launches(mon_env, [idle], {idle[0]: _Alive()})[0] == []               # process còn sống -> không chạy trùng
    recent = _make_run(mon_env, "recent", ok=3, n429=0, age=10, pass_n=2)         # vừa ghi < 150 s (chạy ngoài dashboard)
    assert _launches(mon_env, [recent]) == ([], {"m_recent": "running"})
    stalled = _make_run(mon_env, "stalled", ok=3, n429=4, age=1000, pass_n=4)     # lượt toàn 429, trong cooldown 45 phút
    assert 1000 < cooldown
    assert _launches(mon_env, [stalled]) == ([], {"m_stalled": "cooldown"})
    expired = _make_run(mon_env, "expired", ok=3, n429=4, age=cooldown + 600, pass_n=4)  # hết cooldown -> thử lại
    assert _launches(mon_env, [expired])[0] == [expired]
    done = _make_run(mon_env, "done", ok=10, n429=0, age=4000, pass_n=0)          # đã xong
    assert _launches(mon_env, [done]) == ([], {"m_done": "done"})


def test_supervisor_never_mixes_models(mon_env):
    a = _make_run(mon_env, "a", ok=3, n429=0, age=4000, pass_n=2)
    b = _make_run(mon_env, "b", ok=3, n429=0, age=4000, pass_n=2)
    c = _make_run(mon_env, "c", ok=3, n429=4, age=1000, pass_n=4)  # cooldown: không bị kéo theo
    calls, states = _launches(mon_env, [a, b, c])
    assert calls == [a, b] and states["m_c"] == "cooldown"


def test_launch_command_uses_own_config_out_and_log(mon_env, monkeypatch):
    run = _make_run(mon_env, "x", ok=3, n429=0, age=4000, pass_n=2)
    seen = {}
    monkeypatch.setattr(data.subprocess, "Popen", lambda cmd, **kw: seen.update(cmd=cmd, cwd=kw["cwd"]) or _Alive())
    data.Monitor(True, runs=[run]).launch(*run)
    assert seen["cmd"][seen["cmd"].index("--config") + 1] == run[1] and seen["cmd"][seen["cmd"].index("--out") + 1] == run[2]
    assert (mon_env / run[3]).exists()


# --- server: Host guard, 400/500 bodies ---
def _raw(base_url, path, host=None):
    import http.client
    conn = http.client.HTTPConnection(base_url.split("//")[1], timeout=20)
    conn.putrequest("GET", path, skip_host=True)
    conn.putheader("Host", host or base_url.split("//")[1])
    conn.endheaders()
    r = conn.getresponse()
    return r.status, r.read()


def test_host_header_guard(base_url):
    port = base_url.rsplit(":", 1)[1]
    assert _raw(base_url, "/api/gt")[0] == 200
    assert _raw(base_url, "/api/gt", f"localhost:{port}")[0] == 200
    for bad in ("evil.example", f"evil.example:{port}", "127.0.0.1", f"127.0.0.1.evil.com:{port}"):
        assert _raw(base_url, "/api/gt", bad)[0] == 403, bad


def test_unknown_model_is_400_and_500_hides_exception(base_url, monkeypatch):
    assert _raw(base_url, "/api/pages?model=nope")[0] == 400
    assert _raw(base_url, "/api/pages?model=gemma-4-31b-it&filter=worse")[0] == 200
    monkeypatch.setattr(data, "results_tables", lambda: (_ for _ in ()).throw(RuntimeError("secret-path D:/x")))
    code, body = _raw(base_url, "/api/results")
    assert code == 500 and b"secret" not in body


def test_asset_whitelist_uses_fullmatch():
    assert data.adjudication_asset("/baigiai_dl_v1/images/a.jpg\n") is None
