"""Save an auditable resume point without modifying existing annotations.

Run: python scripts/gt1026_checkpoint.py
This checks structure and bookkeeping, not transcription accuracy.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import gt1026_tools as gt


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


def main() -> int:
    ids = gt.all_ids()
    if not ids:
        raise SystemExit('No source images found; refusing to save an empty checkpoint.')
    expected = set(ids)
    files = {}
    errors = []
    states = Counter()
    ambiguous = []
    page_hashes = {}
    protocols = Counter()
    valid = {}
    for kind in ('A', 'B', 'final'):
        folder = gt.WORK / ('final' if kind == 'final' else f'reads/{kind}')
        files[kind] = {p.stem for p in folder.glob('*.json')}
        valid[kind] = set()
        for sid in sorted(files[kind]):
            if sid not in expected:
                errors.append(dict(kind=kind, id=sid, errors=['not in source image inventory']))
                continue
            try:
                d = gt.load(kind, sid)
                issues = gt.kiem_tra(d, sid, final=kind == 'final')
                if kind == 'final':
                    protocols.update([d.get('quy_trinh', 'double_blind_read+adjudication')])
                    for i, (cell, state) in enumerate(zip(d['cau'], d.get('trang_thai', []))):
                        if bool(cell.get('khong_chac')) != (state == 'ambiguous'):
                            issues.append(f'cell {i}: uncertainty/state mismatch')
                        if '[không đọc được]' in cell.get('noi_dung', '') and state != 'ambiguous':
                            issues.append(f'cell {i}: unreadable content without ambiguous state')
                        for u in cell.get('khong_chac', []):
                            span = u.get('doan', '')
                            source = cell.get(u.get('truong', 'noi_dung')) or ''
                            count = source.count(span) if span else 0
                            occurrence = u.get('lan_xuat_hien')
                            if count > 1 and occurrence is None:
                                issues.append(f'cell {i}: repeated uncertainty span needs lan_xuat_hien')
                            if occurrence is not None and (type(occurrence) is not int or not 1 <= occurrence <= count):
                                issues.append(f'cell {i}: invalid uncertainty occurrence')
                    states.update(d.get('trang_thai', []))
                    page_hashes[sid] = gt.sha(folder / f'{sid}.json')
                    for i, cell in enumerate(d['cau']):
                        if cell.get('khong_chac'):
                            ambiguous.append(dict(id=sid, cell_index=i, so_cau=cell.get('so_cau'), khong_chac=cell['khong_chac']))
                if issues:
                    errors.append(dict(kind=kind, id=sid, errors=issues))
                else:
                    valid[kind].add(sid)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                errors.append(dict(kind=kind, id=sid, errors=[str(exc)]))
    rounds = json.loads((gt.WORK / 'rounds.json').read_text(encoding='utf-8'))
    ordered = list(dict.fromkeys(sid for r in rounds for b in r for sid in b['ids']))
    seen = set(ordered)
    ordered += [sid for sid in ids if sid not in seen]
    queue = []
    for sid in ordered:
        if sid not in expected:
            continue
        if sid in valid['final']:
            continue
        missing = [k for k in ('A', 'B') if sid not in valid[k]]
        action = 'adjudicate' if not missing else 'review_image' if len(missing)==1 else 'read_A_then_review'
        queue.append(dict(id=sid, action=action, missing_reads=missing,
                          existing_final=sid in files['final']))
    queue.sort(key=lambda row: {'adjudicate':0,'review_image':1,'read_A_then_review':2}[row['action']])
    timestamp = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec='seconds')
    snapshot = dict(
        saved_at=timestamp, timezone='Asia/Saigon', dataset=str(gt.DS), source=str(gt.SRC),
        total_pages=len(ids), stored={k: len(v & expected) for k, v in files.items()},
        valid={k: len(v) for k, v in valid.items()}, review_states=dict(states),
        paired_reads=len(valid['A'] & valid['B']),
        protocols=dict(protocols),
        ready_for_image_review=sum(r['action']=='review_image' for r in queue),
        remaining_pages=len(queue), ready_for_adjudication=sum(r['action'] == 'adjudicate' for r in queue),
        next_pages=queue[:12], validation_errors=errors,
        guidelines_sha256=gt.sha(gt.DS / 'GUIDELINES.md'),
        source_inventory_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
        final_sha256=page_hashes,
        limitation='Schema and bookkeeping checks only; no claim of perfect accuracy or human verification.',
    )
    session_ids = [f'lop02_bai02_{n:04}' for n in (13, 14, 15, 16, 18, 19, 20)]
    snapshot['gpt_session_20261027'] = {
        'new_final_ids': [sid for sid in session_ids if sid in valid['final']],
        'source_sha256': {sid: gt.sha(gt.SRC / 'lop02' / 'bai02' / f'{sid}.png')
                          for sid in session_ids if sid in valid['final']},
        'metadata_repairs': ['lop02_bai02_0001', 'lop02_bai02_0038', 'lop18_bai01_0003'],
        'metadata_backup': str(gt.WORK / 'backups' / '20261027_metadata'),
    }
    later_audit = gt.WORK / 'backups' / '20261027_metadata_1439' / 'audit.json'
    if later_audit.exists():
        snapshot['gpt_session_20261027']['later_metadata_repairs'] = json.loads(later_audit.read_text(encoding='utf-8'))
        snapshot['gpt_session_20261027']['later_metadata_audit'] = str(later_audit)
    assignments = gt.WORK / 'team_assignments.json'
    if assignments.exists():
        assigned = json.loads(assignments.read_text(encoding='utf-8'))
        snapshot['team_progress'] = {}
        for agent, pages in assigned.items():
            kind = 'A' if '_blind_A' in agent else 'B' if '_blind_B' in agent else 'final'
            snapshot['team_progress'][agent] = dict(
                output_kind=kind, assigned=pages,
                completed=[s for s in pages if s in valid[kind]],
                pending=[s for s in pages if s not in valid[kind]],
            )
    outputs = {
        'pending_pages.jsonl': ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in queue),
        'ambiguous_cells.jsonl': ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in ambiguous),
        'checkpoint.json': json.dumps(snapshot, ensure_ascii=False, indent=2) + '\n',
    }
    for filename, body in outputs.items():
        write_atomic(gt.WORK / filename, body)
    upcoming = '\n'.join(f"- {r['id']}: {r['action']}" for r in queue[:8])
    resume = f'''# Checkpoint Ground truth — {timestamp}

Dataset: `baigiai_2026_10_26`, {len(ids)} trang không trùng.
Đã lưu: A={snapshot['stored']['A']}, B={snapshot['stored']['B']}, final={snapshot['stored']['final']}.
Có {snapshot['paired_reads']} trang đủ cả hai bản đọc hợp lệ (hai danh sách A/B có thể không hoàn toàn trùng nhau).
Final qua kiểm tra cấu trúc + sổ theo dõi: {len(valid['final'])}.
Còn {len(queue)} trang; {snapshot['ready_for_adjudication']} trang đủ A/B đang chờ phân xử; {snapshot['ready_for_image_review']} trang có một bản chờ kiểm ảnh.
Quy trình các final: {dict(protocols)}.
Trạng thái ô đã lưu: {dict(states)}. Lỗi kiểm tra: {len(errors)}.

## Tiếp tục

1. Đọc `GUIDELINES.md`, `_work/checkpoint.json`, rồi lấy trang đầu trong `_work/pending_pages.jsonl`.
2. Bỏ qua trang final hợp lệ đã tồn tại. Queue và `gt1026_tools.py todo` đều tính theo từng trang. `missing_reads` chỉ mô tả tệp đang thiếu, không yêu cầu tạo B khi action là read_A_then_review.
3. Phân xử trang đủ A/B trước: xem diff, toàn trang, mọi dải; zoom từng ô lệch từ ảnh gốc. Không dùng đồng thuận thay cho xem ảnh.
4. Ghi batch một trang, chạy ingest final ngay và kiểm tra thành công rồi mới sang trang tiếp.
   Trang có một bản: kiểm trực tiếp với ảnh, ghi single_read_image_review và kiem_anh có hash;
   không tạo thêm bản B chỉ để đủ thủ tục. Trang chưa có bản nào: đọc một lượt kỹ,
   kiểm ngay khi chép, lưu A rồi final; không bắt buộc đọc lại toàn trang lần hai.
   Vẫn xem page và mọi strip; chỉ zoom/đọc bổ sung vùng khó. Ghi rõ một lượt trong kiem_anh.ghi_chu.
5. Ô còn bất định phải là ambiguous; không tự hoàn tất chữ mất hoặc công thức bỏ dở. `_work/ambiguous_cells.jsonl` là hàng chờ xem lại, không phải nhãn chắc chắn.
6. Trước khi hết ngữ cảnh, chạy `python scripts/gt1026_checkpoint.py`. Chỉ export bản phát hành khi đủ mọi trang và đã giải quyết lỗi kiểm tra.

Trang tiếp theo:

{upcoming}

Lượt đầu 2026-10-27 bổ sung 7 trang lop02_bai02: 0013–0016, 0018–0020; từ 35 lên 42 trang final.
Người dùng sau đó yêu cầu chia sub-agent và tiếp tục không dừng giữa chừng.
Tiến độ hiện tại ở đầu file phản ánh cả lượt làm song song; nhóm và trang được giao lưu trong `team_assignments.json`,
chi tiết hoàn thành/chưa xong ở `checkpoint.json` mục `team_progress`. Checkpoint là ảnh chụp tiến độ, không có nghĩa đã dừng tác vụ.
Sửa 3 lỗi sổ theo dõi cũ, không thay nội dung chép; bản gốc và audit ở `_work/backups/20261027_metadata/`.
Nguồn quyết định: `_work/batches/gpt_adjudicate_20261027.py`; batch riêng từng trang;
ảnh zoom tại `_work/zoom/GPT_ADJ/`. Không chạy lại script quyết định để ghi đè các bản đã sửa sau này.
Đây là phân xử bằng GPT, không phải xác minh của con người. Không cam kết chính xác tuyệt đối.
Không phát sinh lượt gọi API trả phí riêng trong lượt này; dùng trực tiếp model của phiên.
Không đọc/in nội dung .env. Hash từng file final nằm trong checkpoint.json.
'''
    write_atomic(gt.WORK / 'RESUME.md', resume)
    print(json.dumps({k: snapshot[k] for k in ('stored', 'valid', 'remaining_pages', 'ready_for_adjudication', 'review_states', 'validation_errors', 'next_pages')}, ensure_ascii=False, indent=2))
    return bool(errors)


if __name__ == '__main__':
    raise SystemExit(main())
