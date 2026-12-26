"""Finished work must survive another program briefly holding its files open."""
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from loader import _publish


class TestPublish(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.scratch, self.target = Path(tmp.name) / "shard.partial-1", Path(tmp.name) / "shard"
        self.scratch.mkdir()
        (self.scratch / "block.npy").write_bytes(b"data")

    @unittest.skipUnless(os.name == "nt", "Windows file locking")
    def test_waits_for_a_real_open_file(self):
        reader = (self.scratch / "block.npy").open("rb")
        self.addCleanup(reader.close)
        with self.assertRaises(PermissionError) as blocked:
            self.scratch.rename(self.target)
        self.assertEqual(blocked.exception.winerror, 5)  # as in the failed run on the PC
        threading.Timer(1, reader.close).start()
        _publish(self.scratch, self.target)
        self.assertEqual((self.target / "block.npy").read_bytes(), b"data")

    def test_retries_then_gives_up(self):
        real, blocks = Path.rename, [PermissionError(), PermissionError()]

        def rename(path, target):
            if blocks:
                raise blocks.pop()
            return real(path, target)

        with patch.object(Path, "rename", rename):
            _publish(self.scratch, self.target)
        self.assertTrue(self.target.is_dir())
        self.scratch.mkdir()
        with patch.object(Path, "rename", side_effect=PermissionError), self.assertRaises(PermissionError):
            _publish(self.scratch, self.target.with_name("other"), patience=.2)
        self.assertTrue(self.scratch.is_dir())

    def test_never_replaces_existing_work(self):
        self.target.mkdir()
        with self.assertRaises(FileExistsError):
            _publish(self.scratch, self.target)
        self.assertTrue((self.scratch / "block.npy").is_file())


if __name__ == "__main__":
    unittest.main()
