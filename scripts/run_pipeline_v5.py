"""Reproducible image-layout OCR pipeline with bounded retries and raw receipts.

python scripts/run_pipeline_v5.py --limit 12
python scripts/run_pipeline_v5.py
python scripts/run_pipeline_v5.py --prepare-only
Ground truth is attached only after inference for evaluation, never sent to API.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import mimetypes
import sys
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.api_router import APIKeyRouter
from src.blocks import crop_blocks
from src.inference import _build_payload, _post, _read_error, _extract_text
from src.postprocess import postprocess, strip_markup
from src.structure import validate_structure
from src.tiling import generate_multiscale_tiles


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def variant_of(cfg, config_path):
    return cfg.get("variant") or Path(config_path).stem.removeprefix("config_baigiai_")


def markup_fields(raw, info):
    """strip_markup info computed on the raw model text; only for successful calls."""
    return {} if info.get("error") else {"markup": strip_markup(raw)[1]}


def ensure_manifest(path, manifest):
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != manifest:
            raise ValueError("Run manifest differs. Use a NEW output directory; never mix configurations.")
    else:
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def load_task_context(path, valid_keys):
    """Read task_context.yaml (missing file -> {}); reject unknown keys and malformed entries."""
    path = Path(path)
    if not path.exists():
        return {}
    ctx = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(ctx, dict):
        raise ValueError(f"{path.name}: top level must be a mapping")
    for key, entry in ctx.items():
        if key not in valid_keys:
            raise ValueError(f"{path.name}: unknown key {key!r} (not a lop/bai in metadata.csv)")
        if not isinstance(entry, dict):
            raise ValueError(f"{path.name}: {key}: entry must be a mapping")
        de = entry.get("de_bai", "")
        if not (isinstance(de, str) or (isinstance(de, list) and all(isinstance(x, str) for x in de))):
            raise ValueError(f"{path.name}: {key}: de_bai must be a string or a list of strings")
        if not isinstance(entry.get("chu_de", ""), str):
            raise ValueError(f"{path.name}: {key}: chu_de must be a string")
        kh = entry.get("ky_hieu", [])
        if not isinstance(kh, list) or not all(isinstance(x, str) for x in kh):
            raise ValueError(f"{path.name}: {key}: ky_hieu must be a list of strings")
    return ctx


# Câu nhắc bối cảnh v2 (data/task_context_v1.yaml): khung "bài làm của sinh viên môn …", danh sách dạng câu hỏi,
# bảng ký hiệu, quy tắc dùng bối cảnh và các bước đọc. Bối cảnh chỉ giúp NHẬN RA nét chữ mơ hồ; tài liệu cho thấy
# ngữ cảnh làm VLM "sửa hộ"/viết lại theo lẽ thường (arXiv 2604.22774, 2609.34781) nên quy tắc chặn rõ việc đó.
CONTEXT_RULES_V2 = (
    "Quy tắc dùng bối cảnh: (1) Bối cảnh CHỈ để nhận ra chữ, ký hiệu khi nét mơ hồ; nét rõ thì chép theo nét. "
    "(2) Bài làm có thể SAI: chép đúng cái sinh viên viết kể cả sai số, sai công thức, sai chính tả; KHÔNG chép lại đề, "
    "KHÔNG viết thêm bước, kết quả hay dòng nào không có trên ảnh. (3) Tên biến, đoạn code giữ nguyên chữ cái, dấu "
    "gạch dưới, hoa/thường; KHÔNG thêm dấu tiếng Việt vào tên biến. (4) Một ký hiệu trong cùng ô đọc thống nhất một "
    "cách, ưu tiên ký hiệu trong bảng ký hiệu khi nét giống nhau (ví dụ λ với R/v, β với B, r với v). "
    "Các bước đọc mỗi ô: B1 đếm số dòng viết tay trong ô (kể cả dòng ngắn ở cột bên phải); B2 chép lần lượt từng "
    "dòng trên xuống, trong một dòng từ trái sang phải, bài chia hai cột thì chép hết cột trái rồi tới cột phải; "
    "B3 đoạn có nét gạch ngang, gạch chéo, gạch xoắn hoặc tô đậm đè lên chữ là gạch xóa: bọc trong <del>...</del> "
    "(gạch phân số, dấu trừ, gạch chân, mũi tên không phải gạch xóa); đoạn bị tô kín không đọc được ghi "
    "<del>[không đọc được]</del>; B4 kiểm lại: số dòng đã chép khớp số dòng đã đếm, không dòng nào bị lặp. ")


def context_block_v2(context):
    """Đoạn bối cảnh v2 cho một đề ("" nếu không có bối cảnh)."""
    if not context or not any(context.get(k) for k in ("chu_de", "de_bai", "ky_hieu")):
        return ""
    de = context.get("de_bai") or []
    de = [de] if isinstance(de, str) else de
    out = ["Bối cảnh: đây là bài làm viết tay của sinh viên đại học"]
    out.append(f", môn/chủ đề: {context['chu_de'].strip().rstrip('.')}. " if context.get("chu_de") else ". ")
    if de:
        out.append("Đề gồm các dạng câu hỏi sau (thứ tự câu có thể đảo giữa các sinh viên; KHÔNG chép đề vào bài làm): "
                   + " ".join(f"({i}) {d.strip().rstrip('.')}." for i, d in enumerate(de, 1)) + " ")
    if context.get("ky_hieu"):
        out.append(f"Ký hiệu hay dùng: {'; '.join(context['ky_hieu'])}. ")
    return "".join(out) + CONTEXT_RULES_V2


def context_block_kyhieu(context):
    """Chỉ bảng ký hiệu của đề ("" nếu không có): phân tích lỗi bench cho thấy phần bối cảnh sửa được chủ yếu là nhầm ký
    hiệu (β→b, r→v, η↔n, λ…) và tên biến code; mô tả đề dễ kích thích mô hình tự giải tiếp nên bỏ."""
    if not context or not context.get("ky_hieu"):
        return ""
    return ("Ký hiệu hay dùng trong bài (CHỈ để nhận ra nét mơ hồ; nét rõ thì chép theo nét, không thêm chữ): "
            f"{'; '.join(context['ky_hieu'])}. Tên biến, code giữ nguyên chữ cái và dấu gạch dưới, không thêm dấu "
            "tiếng Việt. ")


def make_prompt(kind, count, cfg, context=None):
    if count:
        head = (f"Ảnh 1 là toàn trang để tham khảo bố cục, KHÔNG chép riêng ảnh 1. "
                   f"Ảnh 2 đến {count + 1} là {count} ô đã cắt, theo thứ tự từ trên xuống. "
                   f"Chỉ xuất ĐÚNG {count} khối trả lời, mỗi ảnh cắt ứng với một khối. "
                   "Mỗi khối xuất đúng một lần, kể cả khối trắng. ")
    else:
        head = ("Ảnh 1 là toàn trang, hai ảnh tiếp theo là các nửa trang phóng to có vùng gối nhau. "
                   "Chép mỗi ô đúng một lần; không chép lặp phần xuất hiện ở nhiều ảnh. ")
    parts = []
    context = context if cfg.get("use_task_context") else None  # v5 control: never add context
    if cfg.get("context_prompt") == "v2":
        return context_block_v2(context) + head + cfg["prompts"][kind]
    if cfg.get("context_prompt") == "kyhieu":
        return context_block_kyhieu(context) + head + cfg["prompts"][kind]
    if context and isinstance(context.get("de_bai"), str) and context.get("de_bai"):
        parts.append(f"Đề: {context['de_bai'].strip().rstrip('.')}. ")
    if context and context.get("ky_hieu"):
        parts.append(f"Ký hiệu: {'; '.join(context['ky_hieu'])}. ")
    if parts:
        head = "Bối cảnh (chỉ để nhận ra chữ, KHÔNG dùng để sửa hay giải bài): " + "".join(parts) + head
    return head + cfg["prompts"][kind]


class BoundedClient:
    def __init__(self, cfg):
        self.cfg = cfg
        self.router = APIKeyRouter(rpm_limit=cfg["rpm_per_key"], cooldown_seconds=65)
        self.lock = threading.Lock()
        self.blocked = set()

    def send(self, payload):
        started = time.monotonic()
        receipts = []
        model = self.cfg["model"]
        deadline = started + self.cfg["page_timeout"]
        last_error = "quota_wait_timeout"
        while len(receipts) < self.cfg["max_attempts"] and time.monotonic() < deadline:
            slot = None
            with self.lock:
                usable = [s for s in self.router.slots if s.name not in self.blocked]
                if not usable:
                    return "", {"error": "no_available_credentials", "attempt_receipts": receipts}
                for s in usable:
                    if self.router.ready(s, model):
                        self.router.take(s, model)
                        slot = s
                        break
            if slot is None:
                time.sleep(.5)
                continue
            t0 = time.monotonic()
            receipt = {"attempt": len(receipts) + 1, "key_name": slot.name}
            try:
                body = _post(model, slot.key, payload, max(1, min(self.cfg["request_timeout"], deadline - t0)))
                self.router.report_success(slot.key, model)
                text, finish = _extract_text(body)
                usage = body.get("usageMetadata") or {}
                receipt.update(status=200, finish_reason=finish,
                               prompt_tokens=int(usage.get("promptTokenCount") or 0),
                               output_tokens=int(usage.get("candidatesTokenCount") or 0) + int(usage.get("thoughtsTokenCount") or 0),
                               thought_tokens=int(usage.get("thoughtsTokenCount") or 0))
                last_error = None if text.strip() and finish != "MAX_TOKENS" else "empty_or_truncated_response"
            except urllib.error.HTTPError as exc:
                info = _read_error(exc)
                receipt.update(status=exc.code, quota_id=info.quota_id)
                last_error = f"HTTP_{exc.code}"
                if exc.code in (401, 403, 404) or (exc.code == 429 and "perday" in info.quota_id.lower()):
                    with self.lock:
                        self.blocked.add(slot.name)
                elif exc.code == 429:
                    self.router.report_rate_limit(slot.key, model, cooldown=info.retry_delay, quota_id=info.quota_id)
                else:
                    self.router.cooldown_key(slot.key, model, 5)
                text, finish = "", ""
            except (OSError, json.JSONDecodeError) as exc:
                # Exception text can contain a request URL/API key: log type only.
                last_error = type(exc).__name__
                receipt["error_type"] = last_error
                self.router.cooldown_key(slot.key, model, 5)
                text, finish = "", ""
            receipt["latency_ms"] = round((time.monotonic() - t0) * 1000, 2)
            receipts.append(receipt)
            if last_error is None:
                return text, {"error": None, "finish_reason": finish, "attempt_receipts": receipts,
                              "latency_ms": receipt["latency_ms"], "wall_ms": (time.monotonic() - started) * 1000,
                              **{k: sum(x.get(k, 0) for x in receipts) for k in ["prompt_tokens", "output_tokens", "thought_tokens"]}}
            if receipt.get("status") == 400:
                break
        return "", {"error": last_error, "attempt_receipts": receipts, "wall_ms": (time.monotonic() - started) * 1000}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_baigiai_v5.yaml")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, help="Concurrent requests for this invocation; recorded separately")
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    config_path = ROOT / args.config
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    out = ROOT / (args.out or cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    metadata = {r["sample_id"]: r["content_type"].removeprefix("phieu_") for r in csv.DictReader((ROOT / "data/baigiai/metadata.csv").open(encoding="utf-8"))}
    image_dir = ROOT / "data/baigiai/images/test"
    ctx_path = ROOT / "data/baigiai/task_context.yaml"
    use_ctx = bool(cfg.get("use_task_context"))  # v5 control must not get context
    task_ctx = load_task_context(ctx_path, {"/".join(s.split("_")[:2]) for s in metadata}) if use_ctx else {}
    manifest = {"pipeline": "v5.1", "config": cfg,
                "sources": {p: digest(ROOT / p) for p in ["scripts/run_pipeline_v5.py", "src/structure.py", "src/blocks.py", "src/tiling.py", "src/postprocess.py", "src/inference.py", "src/api_router.py"]},
                "metadata_sha256": digest(ROOT / "data/baigiai/metadata.csv"),
                "labels_sha256": {s: digest(ROOT / "data/baigiai/labels/test" / f"{s}.txt") for s in sorted(metadata)},
                "images_sha256": {s: digest(image_dir / f"{s}.png") for s in sorted(metadata)}}
    if use_ctx and ctx_path.exists():  # absent for legacy runs, so their manifests still match
        manifest["task_context_sha256"] = digest(ctx_path)
    workers = args.workers if args.workers is not None else cfg["workers"]
    if workers < 1:
        raise ValueError("workers must be positive")
    # Deterministic order spreads the first smoke batch across class/exercise names.
    ids = sorted(metadata, key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    if args.ids:
        requested = set((ROOT / args.ids).read_text(encoding="utf-8").split())
        if requested - set(metadata):
            raise ValueError("Unknown image IDs")
        ids = [s for s in ids if s in requested]
        manifest["ids_sha256"] = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
        manifest["config_sha256"] = digest(config_path)
    ensure_manifest(out / "manifest.json", manifest)
    if args.limit:
        ids = ids[:args.limit]
    target = out / "predictions.jsonl"
    latest = {}
    if target.exists():
        for line in target.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if not r.get("error") or r["sample_id"] not in latest:
                latest[r["sample_id"]] = r
    todo = [s for s in ids if s not in latest or latest[s].get("error")]
    print(f"{variant_of(cfg, config_path)} model={cfg['model']}; scheduled={len(ids)}; pending={len(todo)}; output={out}", flush=True)
    if args.prepare_only:
        return 0
    with (out / "invocations.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"started_unix": time.time(), "workers": workers,
                                 "scheduled_ids": ids, "pending_ids": todo}) + "\n")
    load_dotenv(ROOT / ".env")
    client = BoundedClient(cfg)
    write_lock = threading.Lock()
    completed = [0]
    def one(sid):
        kind = metadata[sid]
        path = image_dir / f"{sid}.png"
        crops = crop_blocks(path, out / "blocks")
        # Template information is supplied metadata, not answer ground truth.
        trusted = bool(crops) and len(crops) == {"A": 5, "B": 3}[kind]
        extra = crops if trusted else [Path(p) for p in generate_multiscale_tiles(sid, path, out / "tiles", 2, .15)]
        count = len(crops) if trusted else None
        images = [(path.read_bytes(), "image/png")] + [(p.read_bytes(), mimetypes.guess_type(p)[0] or "image/png") for p in extra]
        prompt = make_prompt(kind, count, cfg, task_ctx.get("/".join(sid.split("_")[:2])))  # sample_id = lopNN_baiNN_NNNN
        payload = _build_payload(images, "image/png", prompt, cfg["thinking_level"], cfg["system_instruction"],
                                 cfg.get("temperature"), cfg.get("media_resolution"))
        raw, info = client.send(payload)
        normal = postprocess(raw, "phieu_" + kind) if not info.get("error") else raw
        repaired = validate_structure(normal, count)
        record = {"sample_id": sid, "model_name": cfg["model"], "variant": variant_of(cfg, config_path),
                  "prediction": repaired.text, "raw_prediction": raw, "structure_flags": repaired.flags,
                  "expected_cells": count, "removed_blocks": repaired.removed_blocks,
                  "mode_used": "crops" if trusted else "tiles", "phieu": kind,
                  "ground_truth": (ROOT / "data/baigiai/labels/test" / f"{sid}.txt").read_text(encoding="utf-8"),
                  "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                  "image_sha256": manifest["images_sha256"][sid], **markup_fields(raw, info), **info}
        with write_lock:
            with target.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            latest[sid] = record
            completed[0] += 1
            print(f"{completed[0]}/{len(todo)} {sid}: {info.get('error') or 'OK'} {repaired.flags}", flush=True)
        return record
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))
    summary = {"expected": len(ids), "success": sum(s in latest and not latest[s].get("error") for s in ids),
               "failed": sum(s in latest and bool(latest[s].get("error")) for s in ids),
               "missing": sum(s not in latest for s in ids)}
    (out / "completion.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary, flush=True)
    return 0 if not summary["failed"] and not summary["missing"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
