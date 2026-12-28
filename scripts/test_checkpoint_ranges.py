"""Network-free scanner checks. Run with python -B scripts/test_checkpoint_ranges.py."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import header_inventory as h
from gguf_ranges import directory


class CheckpointRanges(unittest.TestCase):
    def test_http(self):
        file = dict(rfilename='model.safetensors',size=99)
        response=MagicMock(status_code=200,headers={})
        response.__enter__.return_value=response
        client=MagicMock()
        client.get.return_value=response
        with patch.object(h.local,'client',client,create=True):
            def read():
                return h.read_range('demo/test','a'*40,file,0,8)
            with self.assertRaises(ValueError):
                read()
            response.status_code=206
            response.headers={'Content-Range':'bytes 0-7/100'}
            with self.assertRaises(ValueError):
                read()
            response.raw.read.assert_not_called()
            response.headers={'Content-Range':'bytes 0-7/99'}
            response.raw.read.return_value=b'12345678'
            self.assertEqual(read(),b'12345678')
            response.raw.read.assert_called_once_with(8)
            self.assertEqual(client.get.call_args.kwargs['headers']['Range'],'bytes=0-7')

    def test_complete_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            src={'sources':{'a/b':dict(meta='a.meta.json',sha='a'*40)}}
            (folder/'manifest.json').write_text(json.dumps(src))
            for name,expected in [('model.safetensors',1),('model-00001-of-00002.safetensors',0),
                                  ('model-00001-of-00001.safetensors',1)]:
                meta=dict(id='a/b',sha='a'*40,safetensors=dict(total=1),siblings=[dict(rfilename=name)])
                (folder/'a.meta.json').write_text(json.dumps(meta))
                self.assertEqual(len(h.targets(folder,3)),expected)

    def test_safetensors(self):
        for dtype,shape,offsets,expected in [('BF16',[4],[0,8],True),('U8',[4],[0,8],False),
                ('F16',[4],[1,9],False),('unknown',[4],[0,8],False)]:
            raw=json.dumps(dict(w=dict(dtype=dtype,shape=shape,data_offsets=offsets))).encode()
            if expected:
                self.assertEqual(h.safe_header(raw,len(raw)+16),[['w','BF16',[4],8]])
            else:
                with self.assertRaises(ValueError):
                    h.safe_header(raw,len(raw)+16)
        with self.assertRaises(ValueError):
            h.safe_header(b'{"x":1,"x":2}',21)

    def test_gguf_boundary(self):
        header = struct.pack('<4sIQQ',b'GGUF',3,1,0)+struct.pack('<Q1sIQIQ',1,b'w',1,32,39,0)
        def read(start,n):
            self.assertLessEqual(start+n,len(header))
            return header[start:start+n]
        self.assertEqual(header,directory(read))
        with self.assertRaises(ValueError):
            directory(lambda start,n:header[:10])


if __name__=='__main__':
    unittest.main()
