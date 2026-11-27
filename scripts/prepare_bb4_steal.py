"""Select STEAL intervals from frozen BB3 labels while preserving its game split."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tarfile


def prepare(root):
    source_path = root / 'source_manifest.json'
    manifest = json.loads(source_path.read_text())
    assert manifest['event'] == 'THREE_POINTER_MADE'
    archive_path = root / 'label_snapshot.tar.gz'
    with tarfile.open(archive_path) as archive:
        labels = {Path(member.name).name: archive.extractfile(member).read()
                  for member in archive.getmembers()
                  if member.isfile() and member.name.endswith('_labels.json')}
    for entry in manifest['games']:
        body = labels[entry['id'] + '_labels.json']
        doc = json.loads(body)
        assert doc['video_id'] == entry['id']
        assert hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest() == entry['label_semantic_sha256']
        assert hashlib.sha256(body).hexdigest() == entry['local_label_sha256']
        intervals, seen = [], set()
        for ann in doc['annotations']:
            if ann['event'] != 'STEAL':
                continue
            start, end = float(ann['start_seconds']), float(ann['end_seconds'])
            limit = entry['rows'] / 2
            assert 0 <= start < end <= limit + .5
            assert end - start == 10 or (0 < end - start < 10 and abs(end - limit) <= .5)
            assert start not in seen, (entry['id'], 'Duplicate steal')
            seen.add(start)
            intervals.append(dict(start_sec=start, end_sec=end, annotation_id=ann['id'],
                                  end_time_basis=ann.get('end_time_basis')))
        entry['intervals'] = sorted(intervals, key=lambda a: a['start_sec'])
    split = manifest['split']
    parts = [split[k] for k in ('train_game_ids', 'val_game_ids', 'test_game_ids')]
    assert [len(p) for p in parts] == [263, 94, 19]
    assert len(set(sum(parts, []))) == len(manifest['games']) == 376
    assert len({g['feature_sha256'] for g in manifest['games']}) == 376
    summary = {}
    for name, ids in zip(('train', 'validation', 'test'), parts):
        entries = [g for g in manifest['games'] if g['id'] in set(ids)]
        total = sum(len(g['intervals']) for g in entries)
        assert total > 0
        summary[name] = dict(games=len(entries), steals=total,
                             games_with_steals=sum(bool(g['intervals']) for g in entries),
                             games_without_steals=sum(not g['intervals'] for g in entries),
                             leagues=dict(Counter(g['league'] for g in entries)))
    manifest.update(event='STEAL', event_duration_seconds=10,
                    label_source='Frozen BB3 exported NBA/NCAA Gemini labels; STEAL only; original 10-second intervals; not independently verified',
                    model_reference=f's3://{os.environ["BASKETBALL_S3_BUCKET"]}/training/models/basketball/bb3-three-pointer.pt',
                    source_manifest_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                    label_snapshot_sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest(),
                    test_usage_note='Same BB3 test-game split, previously evaluated for three-pointers; excluded from steal training and validation')
    for name, value in [('input_manifest.json', manifest), ('split.json', split), ('dataset_summary.json', summary)]:
        path = root / name
        assert not path.exists(), f'Already prepared: {path}'
        path.write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir', type=Path, required=True)
    prepare(parser.parse_args().workdir)
