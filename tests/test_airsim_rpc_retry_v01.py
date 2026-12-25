import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'tools')]
from airsim_rpc_retry_v01 import ImageRetryClient
from collect_continuous_v02 import acquire


class RetryTests(unittest.TestCase):
    def test_reconnect_paused_and_success(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = Mock(), Mock()
            first.simGetImages.side_effect = TimeoutError('slow')
            second.simGetImages.return_value = ['image']
            second.ping.return_value = second.simIsPause.return_value = True
            client = ImageRetryClient(Mock(side_effect=[first,second]),(TimeoutError,),
                                      Path(directory)/'rpc.jsonl',backoff_s=0)
            client.context('straight_5',6)
            self.assertEqual(client.simGetImages('requests'),['image'])
            first.client.close.assert_called_once()
            second.simGetImages.assert_called_once_with('requests')
            self.assertIn('image_timeout',(Path(directory)/'rpc.jsonl').read_text())

    def test_bounded_timeout_and_no_retry_on_other_error(self):
        for error, expected in [(TimeoutError('slow'),3),(ValueError('bad'),1)]:
            with tempfile.TemporaryDirectory() as directory:
                source = Mock()
                source.simGetImages.side_effect = error
                source.ping.return_value = source.simIsPause.return_value = True
                client = ImageRetryClient(lambda:source,(TimeoutError,),
                                          Path(directory)/'rpc.jsonl',backoff_s=0)
                with self.assertRaises(type(error)):
                    client.simGetImages([])
                self.assertEqual(source.simGetImages.call_count,expected)

    def test_unpaused_retry_aborts(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = Mock(), Mock()
            first.simGetImages.side_effect = TimeoutError('slow')
            second.ping.return_value = True
            second.simIsPause.return_value = False
            client = ImageRetryClient(Mock(side_effect=[first,second]),(TimeoutError,),
                                      Path(directory)/'rpc.jsonl',backoff_s=0)
            with self.assertRaisesRegex(RuntimeError,'paused'):
                client.simGetImages([])
            second.simGetImages.assert_not_called()

    def test_primary_error_preserved_when_restore_fails(self):
        for restore in (False, RuntimeError('restore RPC failed')):
            with tempfile.TemporaryDirectory() as directory:
                session = Mock()
                session.capture.side_effect = TimeoutError('image failed')
                if isinstance(restore,Exception):
                    session.restore.side_effect = restore
                else:
                    session.restore.return_value = restore
                cfg = {'cases':[{'name':'static','poses':[dict(index=0,distance_m=0,
                                                heading_deg=0,time_ms=0)]}]}
                with self.assertRaisesRegex(TimeoutError,'image failed'):
                    acquire(session,Path(directory),cfg)
                self.assertIn('image failed',(Path(directory)/'primary_error.json').read_text())

    def test_saved_frame_validation_is_not_retried(self):
        # Retrying a complete frame after files were written would collide or conceal bad data.
        with tempfile.TemporaryDirectory() as directory:
            session = Mock()
            session.capture.side_effect = ValueError('Returned pose differs')
            session.restore.return_value = True
            cfg = {'cases':[{'name':'static','poses':[dict(index=0,distance_m=0,
                                            heading_deg=0,time_ms=0)]}]}
            with self.assertRaises(ValueError):
                acquire(session,Path(directory),cfg)
            self.assertEqual(session.capture.call_count,1)

    def test_real_session_retains_three_requests_and_all_frames(self):
        import test_airsim_heading_collection as helper
        from airsim_depth_common_v01 import np, load
        from collect_continuous_v01 import plan
        from collect_airsim_heading import Session
        h = helper.HeadingTests()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            raw, api, cv2 = h.fake(fail=False)
            original = raw.simGetImages
            raw.simGetImages = Mock(side_effect=original)
            client = ImageRetryClient(lambda:raw,(TimeoutError,),out/'rpc.jsonl',backoff_s=0)
            session = Session(client,api,np,cv2,h.route(),h.anchor(),out)
            with patch('collect_airsim_heading.settle_render',side_effect=lambda c,t:c.simPause(True)):
                acquire(session,out,plan(True))
            self.assertEqual(raw.simGetImages.call_count,41*3)
            self.assertEqual(len(load(out/'smoke/rows.json')),41)
            self.assertTrue(load(out/'restore.json')['ok'])


if __name__ == '__main__':
    unittest.main()
