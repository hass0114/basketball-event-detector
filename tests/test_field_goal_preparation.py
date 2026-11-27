import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_basketball_event import prepare, FIELD_GOAL_EVENTS


class FieldGoalPreparationTests(unittest.TestCase):
    def test_selection_deduplication_union_and_split_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = [str(i) for i in range(376)]
            split = dict(train_game_ids=ids[:263], val_game_ids=ids[263:357], test_game_ids=ids[357:])
            games = []
            with tarfile.open(root / 'label_snapshot.tar.gz', 'w:gz') as archive:
                for gid in ids:
                    annotations = [dict(id=i, event=event, start_seconds=start, end_seconds=start+4)
                                   for i, (event, start) in enumerate([
                                       ('THREE_POINTER_MADE', 10), ('AND_ONE', 10),
                                       ('DUNK', 12), ('MID_RANGE_JUMPER', 16),
                                       ('LAYUP', 30), ('STEAL', 40), ('ALLEY_OOP', 50)])]
                    doc = dict(video_id=gid, annotations=annotations)
                    body = json.dumps(doc).encode()
                    member = tarfile.TarInfo(gid + '_labels.json'); member.size = len(body)
                    archive.addfile(member, io.BytesIO(body))
                    games.append(dict(id=gid, league='nba', rows=200, feature_sha256=gid,
                                      local_label_sha256=hashlib.sha256(body).hexdigest(),
                                      label_semantic_sha256=hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()))
            (root / 'source_manifest.json').write_text(json.dumps(dict(event='THREE_POINTER_MADE', games=games, split=split)))
            with patch.dict("os.environ", {"BASKETBALL_S3_BUCKET": "test-bucket"}), \
                 contextlib.redirect_stdout(io.StringIO()):
                prepare(root, 'FIELD_GOAL')
            manifest = json.loads((root / 'input_manifest.json').read_text())
            self.assertEqual(manifest['split'], split)
            self.assertEqual(manifest['source_events'], sorted(FIELD_GOAL_EVENTS))
            intervals = manifest['games'][0]['intervals']
            self.assertEqual([(i['start_sec'], i['end_sec']) for i in intervals], [(10, 16), (16, 20)])
            self.assertEqual(intervals[0]['source_annotation_ids'], [0, 1, 2])
            self.assertEqual(intervals[0]['source_events'], ['AND_ONE', 'DUNK', 'THREE_POINTER_MADE'])
            summary = json.loads((root / 'dataset_summary.json').read_text())
            for name, n in [('train', 263), ('validation', 94), ('test', 19)]:
                self.assertEqual(summary[name]['events'], n*2)
                self.assertEqual(summary[name]['duplicate_intervals_removed'], n)
                self.assertEqual(summary[name]['overlapping_intervals_merged'], n)


if __name__ == '__main__':
    unittest.main()
