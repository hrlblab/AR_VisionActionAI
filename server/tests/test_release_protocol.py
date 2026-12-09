"""Integrity and relocation checks for the bundled, reviewed camera protocol."""
import hashlib
import json
from pathlib import Path
import tempfile
import shutil
import unittest

from agent.lego_live import load_protocol

ROOT = Path(__file__).resolve().parents[1]


class ReleaseProtocolTests(unittest.TestCase):
    def test_registry_is_relative_and_only_contains_camera_modes(self):
        config = json.loads((ROOT / 'lego_camera_protocols.json').read_text())
        self.assertEqual({p['mode'] for p in config['protocols']}, {'assemble', 'remove'})
        for entry in config['protocols']:
            self.assertFalse(Path(entry['path']).is_absolute())
            self.assertTrue((ROOT / entry['path'] / 'protocol.json').is_file())

    def test_reference_checksums(self):
        root = ROOT / 'protocols/lego-demo'
        manifest = json.loads((root / 'protocol.json').read_text())
        for name, expected in manifest['files'].items():
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), expected)

    def test_protocol_loads_after_relocation_for_both_modes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'relocated-protocol'
            shutil.copytree(ROOT / 'protocols/lego-demo', root)
            for mode in ('assemble', 'remove'):
                with self.subTest(mode=mode):
                    protocol = load_protocol(root, mode=mode)
                    self.assertEqual(protocol.state_count, 4)
                    self.assertEqual(set(protocol.surfaces), {'first', 'second', 'third'})
                    self.assertIsNotNone(protocol.rotation_plan)


if __name__ == '__main__':
    unittest.main()
