import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import download_ourset as download


class Response(io.BytesIO):
    def __init__(self, data, status=200, headers=None):
        super().__init__(data)
        self.status = status
        self.headers = headers or {}


class DownloadTests(unittest.TestCase):
    def test_resume_verification_and_skip(self):
        content = b'official-tiff-content'
        record = dict(path='Image/test.tif', size=len(content),
                      sha256=hashlib.sha256(content).hexdigest())
        source = dict(repo_id='RainY197/OurSet', revision='fixed-revision')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / record['path']
            target.parent.mkdir()
            partial = target.with_suffix('.tif.part')
            partial.write_bytes(content[:5])
            response = Response(content[5:], 206, {'Content-Range': f'bytes 5-{len(content)-1}/{len(content)}'})
            with patch.object(download, 'urlopen', return_value=response) as request:
                download.download_file(root, source, record)
                self.assertEqual(request.call_args.args[0].get_header('Range'), 'bytes=5-')
                self.assertIn('/fixed-revision/', request.call_args.args[0].full_url)
            self.assertEqual(target.read_bytes(), content)
            self.assertFalse(partial.exists())
            with patch.object(download, 'urlopen') as request:
                download.download_file(root, source, record)
                request.assert_not_called()
            target.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError, 'differs'):
                download.download_file(root, source, record)
            self.assertEqual(target.read_bytes(), b'wrong')

    def test_range_ignored_and_corrupt_response_not_published(self):
        content = b'abcde'
        record = dict(path='test.tif', size=5, sha256=hashlib.sha256(content).hexdigest())
        source = dict(repo_id='RainY197/OurSet', revision='fixed')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            partial = root / 'test.tif.part'
            partial.write_bytes(b'ab')
            with patch.object(download, 'urlopen', return_value=Response(b'xxxxx')):
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    download.download_file(root, source, record)
            self.assertEqual(partial.read_bytes(), b'xxxxx')
            self.assertFalse((root / 'test.tif').exists())


if __name__ == '__main__':
    unittest.main()
