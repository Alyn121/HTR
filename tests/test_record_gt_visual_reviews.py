import hashlib
import json
import sys

import pytest

from scripts import record_gt_visual_reviews as recorder


def setup_revision(tmp_path, monkeypatch):
    version = tmp_path / 'revision'
    (version / 'source').mkdir(parents=True)
    (version / 'reviews').mkdir()
    page = {'file': 'sample.png', 'cau': [{'so_cau': '11', 'noi_dung': 'chữ', 'khong_chac': []}]}
    (version / 'source/ground_truth.jsonl').write_text(json.dumps(page), encoding='utf-8')
    (version / 'manifest.json').write_text(json.dumps({
        'release_status': 'draft', 'policy': 'verbatim', 'images_sha256': {'sample': 'image'}}), encoding='utf-8')
    monkeypatch.setattr(recorder, 'ROOT', tmp_path)
    monkeypatch.setattr(recorder, 'VERSION', version)
    batch = tmp_path / 'batch.json'
    decision = {'sample_id': 'sample', 'viewed_scope': 'full image', 'cells': [
        {'cell': 0, 'status': 'corrected', 'reason': 'Read visible abbreviation',
         'updates': {'noi_dung': 'đvị'}}]}
    batch.write_text(json.dumps([decision], ensure_ascii=False), encoding='utf-8')
    return version, batch, decision


def test_default_refuses_overwrite_and_amendment_preserves_exact_old_bytes(tmp_path, monkeypatch):
    version, batch, _ = setup_revision(tmp_path, monkeypatch)
    old_bytes = b'{"old": "decision"}\r\n'
    review = version / 'reviews/sample.json'
    review.write_bytes(old_bytes)
    monkeypatch.setattr(sys, 'argv', ['record', str(batch)])
    with pytest.raises(ValueError, match='Refuse duplicate'):
        recorder.main()
    assert review.read_bytes() == old_bytes
    monkeypatch.setattr(sys, 'argv', ['record', str(batch), '--replace-with-archive'])
    recorder.main()
    sha = hashlib.sha256(old_bytes).hexdigest()
    assert (version / f'review_history/sample.{sha}.json').read_bytes() == old_bytes
    revised = json.loads(review.read_text(encoding='utf-8'))
    assert revised['cells'][0]['updates']['noi_dung'] == 'đvị'
    assert revised['supersedes_review_sha256'] == sha


def test_invalid_amendment_cannot_write_or_archive(tmp_path, monkeypatch):
    version, batch, decision = setup_revision(tmp_path, monkeypatch)
    old_bytes = b'old review bytes'
    (version / 'reviews/sample.json').write_bytes(old_bytes)
    decision['cells'][0]['status'] = 'ambiguous'
    batch.write_text(json.dumps([decision]), encoding='utf-8')
    monkeypatch.setattr(sys, 'argv', ['record', str(batch), '--replace-with-archive'])
    with pytest.raises(ValueError, match='needs explicit annotation'):
        recorder.main()
    assert (version / 'reviews/sample.json').read_bytes() == old_bytes
    assert not (version / 'review_history').exists()


def test_amendment_requires_existing_review(tmp_path, monkeypatch):
    version, batch, _ = setup_revision(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, 'argv', ['record', str(batch), '--replace-with-archive'])
    with pytest.raises(ValueError, match='absent review'):
        recorder.main()
    assert not (version / 'reviews/sample.json').exists()
