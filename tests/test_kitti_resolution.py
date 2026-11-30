"""Pixel-center calibration and native multi-resolution KITTI preparation."""
from contextlib import redirect_stdout, redirect_stderr
import csv
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from mstd.calibration import inspect_stimulus, file_sha256

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('prepare_kitti_resolution',ROOT/'tools/prepare_kitti_heading_clip.py')
prepare=importlib.util.module_from_spec(spec);spec.loader.exec_module(prepare)


class ResolutionTests(unittest.TestCase):
    def test_calibration_preserves_camera_rays(self):
        projection=np.array([[710,0,607,0],[0,711,185,0],[0,0,1,0]],float)
        for target in ((160,48),(320,96),(640,192),(320,100)):
            k=prepare.scaled_intrinsics(projection,(1226,370),target)
            for x,y in ((0,0),(607,185),(1225,369)):
                u=(x+.5)*target[0]/1226-.5
                v=(y+.5)*target[1]/370-.5
                self.assertAlmostEqual((u-k['cx_px'])/k['fx_px'],(x-607)/710)
                self.assertAlmostEqual((v-k['cy_px'])/k['fy_px'],(y-185)/711)

    def test_legacy_default_calibration_is_exact(self):
        p=np.array([[710,0,607,0],[0,711,185,0],[0,0,1,0]],float)
        sx,sy=160/1226,48/370
        expected=dict(fx_px=710*sx,fy_px=711*sy,cx_px=(607+.5)*sx-.5,cy_px=(185+.5)*sy-.5)
        self.assertEqual(prepare.scaled_intrinsics(p,(1226,370),(160,48)),expected)

    def test_invalid_model_dimensions_rejected_before_source_reads(self):
        with patch('sys.argv',['prepare','--sequence','00','--start','0','--width','18']),redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):prepare.main()

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'ffmpeg/ffprobe required')
    def test_actual_cli_header_metadata_registry_preview_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'project';source=Path(temporary)/'source'
            images=source/'data_odometry_gray/dataset/sequences/00/image_0';images.mkdir(parents=True)
            poses=source/'KITTI_POSE/dataset/poses';poses.mkdir(parents=True)
            transforms=np.tile(np.column_stack((np.eye(3),np.zeros(3))),(14,1,1))
            transforms[:,:,3]=np.column_stack((np.zeros(14),np.zeros(14),np.arange(14)*.104))
            np.savetxt(poses/'00.txt',transforms.reshape(-1,12))
            np.savetxt(images.parent/'times.txt',np.arange(14)*.104)
            (images.parent/'calib.txt').write_text('P0: 30 0 20 0 0 30 12 0 0 0 1 0\n')
            for i in range(14):Image.fromarray(np.full((24,40),i,np.uint8)).save(images/f'{i:06d}.png')
            for relative,fields in [('input/registry.csv',['path','width','height','frames','channels','sha256','scope']),
                                    ('experiments/registry.csv',['id','kind','path','legacy_path','status','parent_run_ids','stimulus_ids','notes'])]:
                path=root/relative;path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('w',newline='') as stream:csv.writer(stream).writerow(fields)
            for relative in ['tools/prepare_kitti_heading_clip.py','src/mstd/egomotion_truth.py']:
                target=root/relative;target.parent.mkdir(parents=True,exist_ok=True)
                original=Path(prepare.__file__) if relative.startswith('tools') else Path(inspect_stimulus.__code__.co_filename).parent/'egomotion_truth.py'
                shutil.copyfile(original,target)
            original_hash=file_sha256(images/'000005.png')
            with patch.object(prepare,'ROOT',root),redirect_stdout(io.StringIO()):
                for options,width,height in [([],160,48),(['--width','24','--height','20'],24,20)]:
                    argv=['prepare','--source',str(source),'--sequence','00','--start','5','--frames','2',*options]
                    with patch('sys.argv',argv):prepare.main()
                    sid=f'kitti00_f000005_f000006__{width}x{height}__f000002__dt104ms__gray_resize__v01'
                    folder=root/'input/stimuli/natural/kitti'/sid
                    self.assertEqual(inspect_stimulus(folder/(sid+'.dat')),dict(width=width,height=height,frames=2,channels=1,type=4))
                    meta=json.loads((folder/(sid+'.dat.json')).read_text())
                    self.assertAlmostEqual(meta['intrinsics_px']['fx_px'],30*width/40)
                    before=file_sha256(folder/(sid+'.dat'))
                    with patch('sys.argv',argv),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):prepare.main()
                    self.assertEqual(file_sha256(folder/(sid+'.dat')),before)
            self.assertEqual(file_sha256(images/'000005.png'),original_hash)
            with (root/'input/registry.csv').open(newline='') as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual([int(row['width']) for row in rows],[160,24])


if __name__=='__main__':unittest.main()
