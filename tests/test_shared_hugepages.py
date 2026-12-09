"""Resource-isolation checks; no host hugepages or devices are accessed."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import dpu_trial


class SharedHugepageTests(unittest.TestCase):
    def test_cleanup_preserves_global_pool_and_foreign_files(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            hd = root / 'hugepages'
            hd.mkdir()
            hp = root / 'reservation'
            hp.write_text('8')
            own = hd / (dpu_trial.PREFIX + 'map_0')
            other = hd / 'other_experimentmap_0'
            similar = hd / (dpu_trial.PREFIX + '_othermap_0')
            own.write_text('own')
            other.write_text('foreign')
            similar.write_text('also foreign')
            with patch.object(dpu_trial, 'HD', hd), patch.object(dpu_trial, 'HP', hp):
                dpu_trial.release_hugepages(True)
                self.assertFalse(own.exists())
                self.assertEqual(other.read_text(), 'foreign')
                self.assertEqual(similar.read_text(), 'also foreign')
                self.assertEqual(hp.read_text(), '8')
                hp.unlink()  # Shared cleanup must not even read the global knob.
                dpu_trial.release_hugepages(True)

    def test_reserved_pages_are_not_available(self):
        with tempfile.TemporaryDirectory() as name:
            with patch.object(dpu_trial, 'HD', Path(name)):
                dpu_trial.shared_pool_ready('HugePages_Free: 3\nHugePages_Rsvd: 1\n')
                with self.assertRaisesRegex(RuntimeError, 'two free'):
                    dpu_trial.shared_pool_ready('HugePages_Free: 3\nHugePages_Rsvd: 2\n')

    def test_project_files_prevent_duplicate_pool_claim(self):
        with tempfile.TemporaryDirectory() as name:
            hd = Path(name)
            (hd / (dpu_trial.PREFIX + 'map_0')).touch()
            with patch.object(dpu_trial, 'HD', hd):
                with self.assertRaisesRegex(RuntimeError, 'Existing project'):
                    dpu_trial.shared_pool_ready('HugePages_Free: 8\nHugePages_Rsvd: 0\n')


if __name__ == '__main__':
    unittest.main()
