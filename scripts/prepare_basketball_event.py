"""Select a basketball event from frozen BB3 labels while preserving its game split."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tarfile


FIELD_GOAL_EVENTS = ('THREE_POINTER_MADE', 'MID_RANGE_JUMPER', 'DUNK', 'AND_ONE')


def merge_field_goal_intervals(intervals):
    """Union overlapping basket labels; touching intervals remain separate plays."""
    merged = []
    for interval in sorted(intervals, key=lambda row: (row['start_sec'], row['end_sec'])):
        interval = dict(interval, source_intervals=[{
            'start_sec': interval['start_sec'], 'end_sec': interval['end_sec']}])
        if merged and interval['start_sec'] < merged[-1]['end_sec']:
            prior = merged[-1]
            prior['end_sec'] = max(prior['end_sec'], interval['end_sec'])
            prior['source_annotation_ids'] = sorted(set(prior['source_annotation_ids'] + interval['source_annotation_ids']))
            prior['source_events'] = sorted(set(prior['source_events'] + interval['source_events']))
            prior['source_intervals'] += interval['source_intervals']
            prior['end_time_basis'] = 'union_of_overlapping_fixed_4s_estimates'
        else:
            merged.append(interval)
    return merged


def prepare(root, event, include_events=None):
    assert event in {'STEAL', 'MID_RANGE_JUMPER', 'FAST_BREAK', 'BLOCK', 'DUNK', 'AND_ONE', 'FIELD_GOAL'}
    if event == 'FIELD_GOAL':
        assert not include_events
        source_events = sorted(FIELD_GOAL_EVENTS)
    else:
        source_events = sorted(set([event] + (include_events or [])))
        assert set(source_events) <= {event, 'ALLEY_OOP'}
        assert len(source_events) == 1 or event == 'DUNK'
    duration = 10 if event == 'STEAL' else 4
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
        intervals, seen = [], {}
        raw_counts = Counter()
        for ann in doc['annotations']:
            if ann['event'] not in source_events:
                continue
            raw_counts[ann['event']] += 1
            start, end = float(ann['start_seconds']), float(ann['end_seconds'])
            limit = entry['rows'] / 2
            assert 0 <= start < end <= limit + .5
            assert end - start == duration or (0 < end - start < duration and abs(end - limit) <= .5)
            if start in seen:
                existing = seen[start]
                assert len(source_events) > 1 and existing['end_sec'] == end, (entry['id'], 'Duplicate event')
                existing['source_annotation_ids'].append(ann['id'])
                existing['source_events'] = sorted(set(existing['source_events'] + [ann['event']]))
                continue
            interval = dict(start_sec=start, end_sec=end, annotation_id=ann['id'],
                            source_annotation_ids=[ann['id']], source_events=[ann['event']],
                            end_time_basis=ann.get('end_time_basis'))
            seen[start] = interval
            intervals.append(interval)
        entry['source_event_counts'] = dict(raw_counts)
        entry['overlapping_intervals_merged'] = 0
        if event == 'FIELD_GOAL':
            merged = merge_field_goal_intervals(intervals)
            entry['overlapping_intervals_merged'] = len(intervals) - len(merged)
            intervals = merged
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
        raw_counts = sum((Counter(g['source_event_counts']) for g in entries), Counter())
        summary[name] = dict(games=len(entries), events=total, source_event_counts=dict(raw_counts),
                             duplicate_intervals_removed=sum(raw_counts.values()) - total - sum(g['overlapping_intervals_merged'] for g in entries),
                             overlapping_intervals_merged=sum(g['overlapping_intervals_merged'] for g in entries),
                             games_with_events=sum(bool(g['intervals']) for g in entries),
                             games_without_events=sum(not g['intervals'] for g in entries),
                             leagues=dict(Counter(g['league'] for g in entries)))
    manifest.update(event=event, source_events=source_events, event_duration_seconds=duration,
                    label_source=f'Frozen BB3 exported NBA/NCAA Gemini labels; {source_events} mapped to {event}; identical intervals deduplicated; original {duration}-second intervals; not independently verified',
                    model_reference=f's3://{os.environ["BASKETBALL_S3_BUCKET"]}/training/models/basketball/bb3-three-pointer.pt',
                    source_manifest_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                    label_snapshot_sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest(),
                    test_usage_note='Same BB3 test-game split, previously evaluated for three-pointers; excluded from this event training and validation')
    if event == 'FIELD_GOAL':
        manifest['interval_merge_policy'] = 'union of strictly overlapping source intervals; touching intervals remain separate'
        manifest['label_source'] += '; overlapping basket intervals unioned to avoid counting one basket twice'
    for name, value in [('input_manifest.json', manifest), ('split.json', split), ('dataset_summary.json', summary)]:
        path = root / name
        assert not path.exists(), f'Already prepared: {path}'
        path.write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir', type=Path, required=True)
    parser.add_argument('--event', choices=['STEAL', 'MID_RANGE_JUMPER', 'FAST_BREAK', 'BLOCK', 'DUNK', 'AND_ONE', 'FIELD_GOAL'], required=True)
    parser.add_argument('--include-event', action='append', choices=['ALLEY_OOP'], default=[])
    args = parser.parse_args()
    prepare(args.workdir, args.event, args.include_event)
