import base64
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from perception.camera_diagnostic_capture import capture_once


class CaptureTests(unittest.TestCase):
    def test_explicit_reason_protocol_and_single_capture(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);req=SimpleNamespace(imageBase64=base64.b64encode(b'exact source').decode())
            result=dict(protocolId='p',guidance=dict(reason='placement_receiver_matches_missing'))
            masks=np.zeros((0,20,20),bool)
            self.assertIsNone(capture_once(root,req,result,masks,masks))
            pending=root/'capture-next.json'
            pending.write_text(json.dumps(dict(id='one',protocolId='other',reasons=[result['guidance']['reason']])))
            self.assertIsNone(capture_once(root,req,result,masks,masks))
            pending.write_text(json.dumps(dict(id='one',protocolId='p',reasons=['another_failure'])))
            self.assertIsNone(capture_once(root,req,result,masks,masks))
            pending.write_text(json.dumps(dict(id='one',protocolId='p',reasons=[result['guidance']['reason']])))
            self.assertEqual(capture_once(root,req,result,masks,masks),str(root/'one'))
            self.assertEqual((root/'one/input.jpg').read_bytes(),b'exact source')
            self.assertIsNone(capture_once(root,req,result,masks,masks))
            self.assertFalse(pending.exists())
    def test_no_path_escape(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'capture-next.json').write_text(json.dumps(dict(id='../escape')))
            with self.assertRaises(ValueError):capture_once(root,None,{},None,None)
    def test_old_request_cannot_capture_a_later_camera_session(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);pending=root/'capture-next.json';pending.write_text('{}')
            with patch('perception.camera_diagnostic_capture.time.time',return_value=pending.stat().st_mtime+601):
                self.assertIsNone(capture_once(root,None,{},None,None))


if __name__=='__main__':unittest.main()
