"""Projection scaling, raw PNG ordering, native DAT decoding and static labels."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
spec=importlib.util.spec_from_file_location('prepare_airsim',ROOT/'tools/prepare_airsim_heading_stimuli.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class PreparationTests(unittest.TestCase):
    def test_projection_and_resize_rays(self):
        a=[[0,1.150368332862854,0,0],[0,0,-3.8345611095428467,0],[0,0,0,10],[-1,0,0,0]]
        k=m.intrinsics_from_projection(a,640,192)
        self.assertAlmostEqual(k['fx_px'],368.1178665161133)
        for size in [(160,48),(320,96)]:
            scaled=m.resize_intrinsics(k,(640,192),size)
            for u,v in [(0,0),(319.5,95.5),(639,191),(123.4,56.7)]:
                un=(u+.5)*size[0]/640-.5;vn=(v+.5)*size[1]/192-.5
                self.assertAlmostEqual((un-scaled['cx_px'])/scaled['fx_px'],(u-k['cx_px'])/k['fx_px'])
                self.assertAlmostEqual((vn-scaled['cy_px'])/scaled['fy_px'],(v-k['cy_px'])/k['fy_px'])
        a[0][2]=.1
        with self.assertRaises(ValueError):m.intrinsics_from_projection(a,640,192)

    def test_native_writer_order_and_no_overwrite(self):
        from mstd.v1_recording import iter_stimulus
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp);rows=[]
            for index,color in enumerate([(255,0,0),(0,255,0),(0,0,255)]):
                folder=source/('f{:06d}'.format(index));folder.mkdir()
                Image.new('RGB',(640,192),color).save(folder/'scene.png')
                rows.append(dict(scene_path=(folder/'scene.png').relative_to(source).as_posix()))
            dat=source/'ordered.dat'
            info,hashes=m.write_dat(dat,source,rows,(160,48))
            self.assertEqual(info['frames'],3)
            self.assertEqual(dat.stat().st_size,25+160*48*3)
            values=[int(image[0,0]) for _,image in iter_stimulus(dat)]
            self.assertEqual(values,[76,150,29])
            before=dat.read_bytes()
            with self.assertRaises(FileExistsError):m.write_dat(dat,source,rows,(160,48))
            self.assertEqual(dat.read_bytes(),before)

    def test_static_labels_and_raw_variation_preserved(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'cache') as tmp:
            root=Path(tmp);source=root/'source';source.mkdir();bundle=root/'bundle';bundle.mkdir()
            rows=[];truth=[]
            for i in range(3):
                folder=source/'frames'/('f{:06d}'.format(i));folder.mkdir(parents=True)
                Image.new('RGB',(640,192),(100+i,100+i,100+i)).save(folder/'scene.png')
                rows.append(dict(index=i,scene_path=(folder/'scene.png').relative_to(source).as_posix(),
                                 depth_path=(folder/'depth.npy').relative_to(source).as_posix(),
                                 scene_timestamp_raw=100+i*999,depth_timestamp_raw=105+i*999))
                truth.append(dict(frame=i,source_lo=0,source_hi=1,alpha_x_deg=None,alpha_y_deg=None,
                                  nominal_speed_mps=0,rotation_step_deg=0))
            (source/'frames.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            m.dump(source/'heading_truth.json',dict(rows=truth))
            m.dump(source/'artifact.json',dict(id='test_static'))
            condition,_=m.make_case(bundle,source,dict(name='static_p000',phase='static',heading_deg=0),rows,
                (160,48),1,dict(fx_px=92,fy_px=92,cx_px=79.5,cy_px=23.5),dict(frame_ms=104,warmup_frames=1))
            result=[json.loads(v) for v in (bundle/'static_p000_truth.jsonl').read_text().splitlines()]
            self.assertTrue(all(r['expected_heading_deg'] is None for r in result))
            self.assertEqual((bundle/'static_p000_source_frames.jsonl').read_bytes(),(source/'frames.jsonl').read_bytes())
            meta=m.load(bundle/'static_p000.dat.json')
            self.assertEqual(meta['frame_ms'],104)
            self.assertEqual(meta['timing']['frames_interpolated'],0)
            from mstd.v1_recording import iter_stimulus
            self.assertEqual([int(im[0,0]) for _,im in iter_stimulus(bundle/condition['dat'])],[100,101,102])


if __name__=='__main__':unittest.main()
