import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cleanup
import stage_source as stage


class StorageTests(unittest.TestCase):
    def test_both_reserves_with_incoming_shard(self):
        def admit(root, t5, incoming):
            with patch.object(stage.shutil, 'disk_usage', side_effect=[type('Usage', (), {'free': n}) for n in (root, t5)]):
                stage.space(incoming)
        # The guard has a 2 GiB margin above each requested floor.
        g = stage.GIB
        admit(52*g, 36*g, 4*g)
        with self.assertRaisesRegex(RuntimeError, '50 GiB floor'): admit(52*g - 1, 100*g, 4*g)
        with self.assertRaisesRegex(RuntimeError, '30 GiB floor'): admit(100*g, 36*g - 1, 4*g)

    def test_sha_and_git_blob_hash_are_distinct(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'input'; path.write_bytes(b'1234')
            self.assertEqual(stage.digest(path, True), hashlib.sha256(b'1234').hexdigest())
            self.assertEqual(stage.digest(path, False), hashlib.sha1(b'blob 4\x001234').hexdigest())

    def test_cleanup_refuses_replacement_and_preserves_neighbor(self):
        with TemporaryDirectory() as tmp, patch.object(Path, 'is_mount', return_value=True), patch.object(cleanup, 'PRIVATE', Path(tmp).resolve()):
            parent = Path(tmp).resolve(); tag = 'phase1-run.Ab12ab12'; run = parent / tag; run.mkdir()
            st = run.stat(); saved = parent / 'other-run'; run.rename(saved); run.mkdir(); (run / 'user-data').touch()
            with self.assertRaisesRegex(ValueError, 'replaced'): cleanup.cleanup(tag, st.st_dev, st.st_ino)
            self.assertTrue((run / 'user-data').is_file()); self.assertTrue(saved.is_dir())
            now = run.stat(); cleanup.cleanup(tag, now.st_dev, now.st_ino); cleanup.cleanup(tag, now.st_dev, now.st_ino)
            self.assertFalse(run.exists()); self.assertTrue(saved.is_dir())

    def test_staging_never_falls_back_to_root(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'source'
            with self.assertRaisesRegex(RuntimeError, 'mounted T5'): stage.stage(path)
            self.assertFalse(path.exists())


if __name__ == '__main__':
    unittest.main()
