"""Record explicitly authored, image-reviewed decisions without auto approval.

The batch is authored by the visual reviewer, never derived from OCR consensus.
All cells and rationale must be explicit. Existing decisions are not overwritten.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

try:
    from .revise_baigiai_gt import ROOT, VERSION, build_pages, page_hash, read_json
except ImportError:  # Direct CLI invocation.
    from revise_baigiai_gt import ROOT, VERSION, build_pages, page_hash, read_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('batch', type=Path)
    ap.add_argument('--replace-with-archive', action='store_true',
                    help='Replace an existing explicitly re-reviewed decision after preserving its exact bytes by SHA256')
    args = ap.parse_args()
    batch = read_json(args.batch)
    manifest = read_json(VERSION / 'manifest.json')
    if manifest['release_status'] != 'draft':
        raise ValueError('Released GT is immutable')
    source = [json.loads(line) for line in (VERSION / 'source/ground_truth.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    indexed = {Path(page['file']).stem: page for page in source}
    stamped = {}
    for decision in batch:
        sid = decision['sample_id']
        existing = (VERSION / 'reviews' / f'{sid}.json').exists()
        if sid in stamped or (existing and not args.replace_with_archive):
            raise ValueError(f'Refuse duplicate/replacing review: {sid}')
        if args.replace_with_archive and not existing:
            raise ValueError(f'Cannot amend absent review: {sid}')
        if not decision.get('viewed_scope') or not decision.get('cells'):
            raise ValueError('Explicit scope and cell decisions required')
        decision.update(reviewer='codex_visual', viewed_image=True,
                        image_sha256=manifest['images_sha256'][sid],
                        source_page_sha256=page_hash(indexed[sid]),
                        review_date=datetime.now(timezone(timedelta(hours=7))).date().isoformat(),
                        decision_source=str(args.batch.relative_to(ROOT) if args.batch.is_absolute() else args.batch))
        stamped[sid] = decision
    # Validate all decisions before any write.
    build_pages([indexed[sid] for sid in stamped], stamped, manifest['images_sha256'], manifest['policy'])
    for sid, decision in stamped.items():
        review_path = VERSION / 'reviews' / f'{sid}.json'
        if args.replace_with_archive:
            old_bytes = review_path.read_bytes()
            old_sha = hashlib.sha256(old_bytes).hexdigest()
            history = VERSION / 'review_history'
            history.mkdir(exist_ok=True)
            archive = history / f'{sid}.{old_sha}.json'
            if archive.exists():
                if archive.read_bytes() != old_bytes:
                    raise ValueError(f'Archive mismatch: {sid}')
            else:
                with archive.open('xb') as stream:
                    stream.write(old_bytes)
            decision['supersedes_review_sha256'] = old_sha
        with review_path.open('w' if args.replace_with_archive else 'x', encoding='utf-8') as stream:
            stream.write(json.dumps(decision, ensure_ascii=False, indent=2))
    print(f'Recorded {len(stamped)} explicitly authored visual reviews')


if __name__ == '__main__':
    main()
