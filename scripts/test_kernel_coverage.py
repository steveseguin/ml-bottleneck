"""Small offline fixtures for cross-repository coverage review."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from check_kernel_coverage import check


class Coverage(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.catalog = self.folder/'catalog.json'
        self.detail = self.folder/'gguf.csv'
        self.groups = self.folder/'projections.csv'
        self.summary = self.folder/'summary.json'
        catalog = dict(
            profiles=[dict(target='A', label=label, types=['Q4_K'], tensorCount=4)
                      for label in ('Q4', 'mixed')],
            rows=[dict(repo=repo, source='headers', revision='v1') for repo in ('A', 'a')],
        )
        raw = json.dumps(catalog, indent=2).encode()
        self.catalog.write_bytes(raw.replace(b'\n', b'\r\n'))
        self.summary.write_text(json.dumps(dict(
            catalog_sha256=hashlib.sha256(raw).hexdigest(), groups=2, entries=6,
            inventories=dict(gguf=2, safetensors=1), matched=dict(gguf=2, safetensors=1))))
        self.detail.write_text('model,format,tensor_type,path,role,outer,inner,tensor_entries,blocks\n'
                               'A,Q4,Q4_K,expert,up,512,2048,2,0 1\n'
                               'A,mixed,Q4_K,expert,up,512,2048,2,0 1\n')
        self.groups.write_text('format,type,path,role,outer,inner,distinct_models,tensor_entries\n'
                               'gguf,Q4_K,expert,up,512,2048,1,4\n'
                               'safetensors,BF16,expert,up,512,2048,1,2\n')

    def test_counts_one_model_across_variants_and_normalizes_windows_line_endings(self):
        self.assertIn('2 GGUF variants and 6 projection entries', check(self.folder, self.catalog))

    def test_rejects_drift_even_when_the_summary_counts_still_agree(self):
        for path, old, new in [
            (self.catalog, 'v1', 'v2'), (self.detail, 'mixed', 'Q4'),
            (self.detail, ',mixed,', ',unknown,'), (self.detail, 'Q4_K', 'Q5_K'),
            (self.detail, '0 1', '0 0'), (self.detail, '2048,2', '2048,3'),
            (self.groups, '1,4', '2,4'), (self.groups, '512,2048', '2048,512'),
            (self.groups, '1,2', '1,3'), (self.groups, 'BF16', ''),
        ]:
            with self.subTest(file=path.name, field=old):
                original = path.read_bytes()
                modified = original.replace(old.encode(), new.encode(), 1)
                self.assertNotEqual(original, modified)
                path.write_bytes(modified)
                try:
                    with self.assertRaises(ValueError):
                        check(self.folder, self.catalog)
                finally:
                    path.write_bytes(original)


if __name__ == '__main__':
    unittest.main()
