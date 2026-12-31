"""python test_count_games.py: count_games.py against the small stand-in for Backblaze of test_get_shards.py."""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import count_games
from test_get_shards import KEYS, Stand


def shard(first, ranks, year):
    """The small file of a shard, one game for each rank."""
    return {"fps": 15, "replays": [{"id": f"{first + n:08x}-0000-4000-8000-000000000000", "rank": rank, "date": f"{year}-03-01T10:00:00Z", "length": 5400,
                                    "players": ["SecretName", "Other"]} for n, rank in enumerate(ranks)]}


class Count(unittest.TestCase):
    def run_job(self, bucket, trouble=(), keys=KEYS):
        out = io.StringIO()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            files = {}
            for n, (name, content) in enumerate(bucket.items()):
                path = Path(tmp) / str(n)
                path.write_text(content if isinstance(content, str) else json.dumps(content))
                files[name] = path, None
            with (Stand(files, listed=3, trouble=trouble) as stand, redirect_stdout(out),
                  mock.patch.dict(os.environ, dict(zip(("B2_APPLICATION_KEY_ID", "B2_APPLICATION_KEY"), keys))),
                  mock.patch.object(sys, "argv", ["count_games.py", "--api", stand.url]), mock.patch("builtins.input", return_value="")):
                try:
                    count_games.main()
                except SystemExit as e:
                    out.write(str(e))
        for secret in (*KEYS, "token-", "SecretName", "holiday"):
            self.assertNotIn(secret, out.getvalue())
        return out.getvalue()

    def test_counts(self):
        bucket = {
            "v2-15hz/gc/shard_00000.json": shard(0, ["supersonic-legend", "grand-champion-1", "grand-champion-1"], 2021),
            "v2-15hz/gc/shard_00200.json": shard(10, ["grand-champion"], 2019),
            "v2-15hz/champ3/shard_00000.json": shard(20, ["champion-3", "champion-3"], 2022) | {"events": {}},
            "v2-15hz/ssl/shard_00000.json": shard(0, ["supersonic-legend"], 2021),
            "v2-15hz/ssl/shard_00000.zst": "x" * 100,
            "v1-10hz/gc/shard_00000.json": {"games": 3}, "v2-15hz/ssl/shard_00001.json": shard(30, ["champion-1"], 2021), "v2-15hz-idm-v2/gc/shard_00000.idm.npz.zst": "x", "v2-15hz-idm-v2/gc/shard_00000.idm.json": {}, "holiday/beach.jpg": "x"}
        text = self.run_job(bucket, trouble={"v2-15hz/ssl/shard_00000.json": [503, "expired", "cut"], "v2-15hz/ssl/shard_00001.json": [403] * 9})
        for line in ("v2-15hz/gc: 2 shards, 1 of them with labels", "4 games, 0 hours, 2019-03 to 2021-03. Each once: 4", "by year: 2019 1, 2021 3",
                     "v2-15hz/champ3: 1 shards, 0 of them with labels", "v2-15hz/ssl: 1 shards, 0 of them with labels",
                     "v1-10hz/gc: 1 shards aren't counted", "v2-15hz/ssl: 1 shards aren't counted", "Different games in all folders together: 6. In more than one folder: 1.", "everything else"):
            self.assertIn(line, text)
        self.assertRegex(text, r"supersonic-legend +1 games,  25%   with labels +1\n +grand-champion-1 +2 games,  50%   with labels +2\n +grand-champion +1 games,  25%   with labels +0")
        self.assertRegex(text, r"those on the PC:\n +supersonic-legend +1 games,  33%")
        self.assertRegex(text, r"champion-3 +2 games, 100%   with labels +0")

    def test_no_entry(self):
        self.assertIn("STOPPED", self.run_job({"v2-15hz/gc/shard_00000.json": shard(0, ["champion-3"], 2021)}, keys=("wrong", "keys")))


if __name__ == "__main__":
    unittest.main()
