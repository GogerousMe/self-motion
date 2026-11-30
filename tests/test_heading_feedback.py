"""Feedback geometry, tick causality, passive monitors and normal entry tests."""
from dataclasses import replace
import importlib.util
import json
from math import exp
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys

import numpy as np

from mstd.data import V1Spec
from mstd.heading_feedback import HeadingFeedback, HeadingFeedbackConfig, TICK_FIELDS
from mstd.model import VisionModel, model_config
from mstd.monitors import ModelMonitors
from mstd.mstd import horizontal_centers
from mstd.tensor_pipeline import TensorMSTd
from mstd.validity import ValidityConfig, decide_validity
from mstd.v1 import ArrayOps


ROOT = Path(__file__).resolve().parents[1]
PROJECTION = str(ROOT/'configs/v1_projection.json')
ANGLES = np.arange(8)*np.pi/4
SPEC = V1Spec(9, 9, tuple(ANGLES), 9, 9, 4, 4)


def fixture(backend='numpy', device='cpu', config=None, dt_ms=1):
    op = ArrayOps(backend, device)
    mst = TensorMSTd(op, SPEC, horizontal_centers(SPEC, [-20, 0, 20]),
                     validity_config=ValidityConfig(mode='geometry_support'))
    units = op.array(np.stack((np.cos(ANGLES), np.sin(ANGLES)), axis=1))
    feedback = HeadingFeedback(op, mst, units, dt_ms, config or HeadingFeedbackConfig(enabled=True))
    return op, mst, feedback


def radial(op, mst):
    vectors = mst.templates[1]*.7
    return dict(vectors=vectors, evidence=.7)


def settings(**changes):
    config = dict(mt_backend='python_spiking', backend='numpy', device='cpu', mt_radius=0,
                  projection_config=PROJECTION, frame_ms=1, spiking=dict(substeps=32),
                  input=dict(kind='v1_recording'), layers=dict(v1=False),
                  mstd_validity=dict(mode='geometry_support'),
                  heading_feedback=dict(enabled=True), progress_every=0)
    config.update(changes)
    return config


def precharge(model):
    v = model.ops.host(model.mstd.templates[len(model.centers)//2])
    units = model.ops.host(model.mt.units)
    model.mt.trace = model.ops.array(50*np.maximum(np.einsum('cyx,dc->dyx', v, units), 0)**8)


class FeedbackTests(unittest.TestCase):
    def test_config_dependencies_and_defaults(self):
        self.assertFalse(model_config()['heading_feedback']['enabled'])
        for bad in (dict(gain_per_ms=-1), dict(gain_per_ms=float('inf')), dict(min_valid_ms=True),
                    dict(max_increment_per_ms='1'), dict(mode='invalid'), dict(enabled=1), dict(gain_per_ms=1e300)):
            with self.assertRaises(ValueError): HeadingFeedbackConfig(**bad)
        for change in (dict(mt_backend='rate'), dict(layers=dict(v1=False, mstd=False)),
                       dict(mstd_validity=dict(mode='legacy_margin'))):
            with self.assertRaises(ValueError): model_config(settings(**change))

    def test_affinity_direction_order_and_template_center(self):
        op, mst, feedback = fixture()
        self.assertAlmostEqual(feedback.affinity[1, 0, 4, 8], 1)
        self.assertAlmostEqual(feedback.affinity[1, 4, 4, 8], 0)
        self.assertAlmostEqual(feedback.affinity[1, 2, 8, 4], 1)
        np.testing.assert_array_equal(feedback.affinity[1, :, 4, 4], 0)
        mt = radial(op, mst)
        mst.step(mt, .05)
        drive = feedback.step(mt)
        self.assertTrue(feedback.state['gate'])
        self.assertAlmostEqual(feedback.state['weights'].sum(), 1, places=6)
        manual = np.einsum('h,hdyx->dyx', feedback.state['weights'], feedback.affinity)
        np.testing.assert_allclose(drive, manual*.001, atol=1e-9)

    def test_scalar_gate_matches_and_rejects_static_uniform_random(self):
        op, mst, feedback = fixture()
        rng = np.random.default_rng(43)
        cases = [radial(op, mst)['vectors'], np.zeros((2,9,9),np.float32),
                 np.stack((np.full((9,9),.7),np.zeros((9,9)))).astype(np.float32)]
        theta = rng.uniform(-np.pi,np.pi,(9,9))
        cases.append(np.stack((np.cos(theta),np.sin(theta))).astype(np.float32)*.7)
        accepted = []
        for vectors in cases:
            mst.reset(); feedback.reset()
            mt = dict(vectors=vectors, evidence=float(np.linalg.norm(vectors,axis=0).mean()))
            result = mst.step(mt, .1)
            drive = feedback.step(mt)
            self.assertEqual(bool(feedback.state['raw_valid']), result['valid'])
            accepted.append(bool(feedback.state['gate']))
            if not result['valid']: np.testing.assert_array_equal(drive, 0)
        self.assertEqual(accepted, [True, False, False, False])

    def test_winner_support_dwell_cap_and_stop_reset(self):
        cfg = HeadingFeedbackConfig(enabled=True, mode='winner', min_valid_ms=3, gain_per_ms=10, max_increment_per_ms=.002)
        op, mst, feedback = fixture(config=cfg)
        mt = radial(op,mst)
        mst.step(mt,.05)
        for i in range(3):
            feedback.step(mt)
            self.assertEqual(bool(feedback.state['gate']),i==2)
        self.assertEqual(np.count_nonzero(feedback.state['weights']),1)
        self.assertLessEqual(float(feedback.state['generated'].max()), .002000001)
        zero = dict(vectors=np.zeros((2,9,9),np.float32),evidence=0.)
        mst.step(zero,.001); feedback.step(zero)
        self.assertFalse(feedback.state['gate'])
        self.assertEqual(feedback.state['consecutive_valid_ms'],0)
        mst.step(mt,.001); feedback.step(mt)
        self.assertFalse(feedback.state['gate'])
        feedback.reset(); self.assertIsNone(feedback.state)
        # An obsolete activity winner cannot receive support from another template.
        mst.activity[:] = 0; mst.activity[0] = .9
        mst.scores[:] = 0; mst.scores[1] = .9
        np.testing.assert_array_equal(feedback.step(mt),0)

    def test_increment_scales_with_tick_duration(self):
        results = []
        for dt_ms in (.5,1,2):
            op,mst,fb = fixture(dt_ms=dt_ms)
            mt=radial(op,mst);mst.step(mt,.05)
            results.append(fb.step(mt)/dt_ms)
        for value in results[1:]: np.testing.assert_array_equal(results[0],value)

    def test_normal_model_delay_and_conductance_decay(self):
        for delay in (1,2):
            model=VisionModel(9,9,settings(spiking=dict(substeps=32,feedback_delay_ticks=delay),
                                         monitors=dict(heading_feedback=True)))
            precharge(model)
            raw=np.zeros((3,28,9,9),np.float32)
            first=model.step(raw,0)['heading_feedback']['generated'].copy()
            self.assertGreater(first.max(),0)
            np.testing.assert_array_equal(model.mt.feedback_ge.g,0)
            for i in range(1,delay):
                model.step(raw,i*.001)
                np.testing.assert_array_equal(model.mt.feedback_ge.g,0)
            model.step(raw,delay*.001)
            np.testing.assert_array_equal(model.mt.feedback_ge.g,first)
            # Disable generation by stopping the MT rate trace, then clear in-flight arrivals.
            for i in range(delay+1,delay*2+3):
                model.mt.trace[:]=0
                model.step(raw,i*.001)
            before=model.mt.feedback_ge.g.copy()
            model.mt.trace[:]=0
            state=model.step(raw,(delay*2+3)*.001)
            np.testing.assert_array_equal(state['heading_feedback']['generated'],0)
            np.testing.assert_allclose(model.mt.feedback_ge.g,before*exp(-.2),atol=1e-9)

    def test_builtin_combines_with_existing_external_controller(self):
        model=VisionModel(9,9,settings(monitors=dict(heading_feedback=True)))
        precharge(model)
        model.set_feedback(lambda ctx: dict(feedback_exc_events=np.full((8,9,9),.0001)))
        raw=np.zeros((3,28,9,9),np.float32)
        generated=model.step(raw,0)['heading_feedback']['generated'].copy()
        model.step(raw,.001)
        np.testing.assert_allclose(model.mt.feedback_ge.g,generated+.0001,atol=1e-10)

    def test_nonzero_feedback_changes_actual_mt_membrane_state(self):
        baseline=VisionModel(9,9,settings(heading_feedback=dict(enabled=False)))
        closed=VisionModel(9,9,settings())
        for model in (baseline,closed): precharge(model)
        raw=np.zeros((3,28,9,9),np.float32)
        baseline.step(raw,0);closed.step(raw,0)
        np.testing.assert_array_equal(baseline.mt.exc.v,closed.mt.exc.v)
        baseline.step(raw,.001);closed.step(raw,.001)
        self.assertGreater(closed.mt.feedback_ge.g.max(),0)
        self.assertGreater(np.max(closed.mt.exc.v-baseline.mt.exc.v),0)

    def test_zero_gain_exact_identity_and_reset(self):
        for backend in ('numpy','torch') if importlib.util.find_spec('torch') else ('numpy',):
            a=VisionModel(9,9,settings(backend=backend,heading_feedback=dict(enabled=False)))
            b=VisionModel(9,9,settings(backend=backend,heading_feedback=dict(enabled=True,gain_per_ms=0),
                                     monitors=dict(heading_feedback=True)))
            raw=np.full((3,28,9,9),20,np.float32)
            for t in range(10):
                sa,sb=a.step(raw,t*.001),b.step(raw,t*.001)
                for key in ('exc_counts','inh_counts','activity'):
                    np.testing.assert_array_equal(a.ops.host(sa['mt'][key]),b.ops.host(sb['mt'][key]))
                self.assertEqual(sa['mstd'],sb['mstd'])
            b.reset(); self.assertIsNone(b.feedback_state)
            self.assertIsNone(b.heading_feedback.state)

    def test_tick_monitors_ignore_frame_stride_and_are_passive(self):
        a=VisionModel(9,9,settings(frame_ms=3))
        b=VisionModel(9,9,settings(frame_ms=3,monitors=dict(heading_feedback=True,every_n_frames=2)))
        precharge(a);precharge(b)
        raw=np.zeros((3,28,9,9),np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            mon=ModelMonitors(tmp,b,{})
            try:
                for t in range(3):
                    sa,sb=a.step(raw,t*.003),b.step(raw,t*.003)
                    np.testing.assert_array_equal(sa['mt']['exc_counts'],sb['mt']['exc_counts'])
                    self.assertEqual(sa['mstd'],sb['mstd'])
                    mon.record(sb,t,0.)
            finally: mon.close(True)
            root=Path(tmp)/'monitors'
            tick=json.loads((root/'heading_feedback_ticks/metadata.json').read_text())
            self.assertEqual(tick['shape'],[9,len(TICK_FIELDS)])
            self.assertEqual(tick['sample_indices'],list(range(9)))
            np.testing.assert_allclose(tick['timestamps_s'],np.arange(1,10)*.001)
            maps=json.loads((root/'heading_feedback_generated/metadata.json').read_text())
            self.assertEqual(maps['sample_indices'],[0,2])

    @unittest.skipUnless(importlib.util.find_spec('torch'),'torch unavailable')
    def test_torch_mapping_and_gate_match_numpy_without_host_calls(self):
        a,ma,fa=fixture(config=HeadingFeedbackConfig(enabled=True,min_valid_ms=3))
        b,mb,fb=fixture('torch',config=HeadingFeedbackConfig(enabled=True,min_valid_ms=3))
        for i in range(4):
            ma.step(radial(a,ma),.001);mb.step(radial(b,mb),.001,return_state=False)
            expected=fa.step(radial(a,ma))
            old_host=b.host
            b.host=lambda value: self.fail('feedback step exported device state')
            try: actual=fb.step(radial(b,mb))
            finally: b.host=old_host
            np.testing.assert_allclose(expected,b.host(actual),atol=1e-8)
            self.assertEqual(bool(fa.state['gate']),bool(fb.state['gate']))

    @unittest.skipUnless(importlib.util.find_spec('torch'),'torch unavailable')
    def test_readonly_v1_rates_have_owned_torch_storage(self):
        op=ArrayOps('torch','cpu')
        rates=np.zeros((3,28,2,2),np.float32)
        rates.flags.writeable=False
        result=op.array(rates)
        np.testing.assert_array_equal(op.host(result),rates)
        self.assertFalse(np.shares_memory(op.host(result),rates))

    @unittest.skipUnless(importlib.util.find_spec('torch'),'torch unavailable')
    def test_torch_tick_avoids_scalar_extraction(self):
        op,mst,feedback=fixture('torch')
        mt=radial(op,mst)
        mst.step(mt,.05,return_state=False)
        # Leave the frame-end validation outside the profiled tick.
        with op.validation_scope():
            with op.torch.profiler.profile(activities=[op.torch.profiler.ProfilerActivity.CPU]) as profile:
                feedback.step(mt)
                feedback.tick_diagnostics(op.zeros((8,9,9)),op.zeros((8,9,9)))
        names={event.key for event in profile.key_averages()}
        self.assertNotIn('aten::item',names)
        self.assertNotIn('aten::_local_scalar_dense',names)

    def test_runner_plans_use_paired_reference_and_explicit_units(self):
        command=[sys.executable,str(ROOT/'tools/run_heading_feedback_end_to_end.py'),
                 '--v1-recording','unused','--frame-ms','104','--plan-only']
        result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        plan=json.loads(result.stdout)
        self.assertIn('off',plan['variants'])
        self.assertEqual(plan['variants']['population_hold100']['min_valid_ms'],100)
        self.assertEqual(plan['mt_branches'],['baseline','spatial_only'])
        self.assertEqual(plan['substeps'],32)
        self.assertEqual(plan['seed'],43)
        result=subprocess.run(command+['--variants','winner_g001'],cwd=ROOT,capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)

    @unittest.skipUnless(importlib.util.find_spec('torch'),'torch unavailable')
    def test_cuda_feedback_stays_on_device_and_zero_gain_reproduces(self):
        import torch
        if not torch.cuda.is_available(): self.skipTest('CUDA unavailable on this host')
        models=[VisionModel(9,9,settings(backend='torch',device='cuda',frame_ms=3,
                 heading_feedback=dict(enabled=enabled,gain_per_ms=0))) for enabled in (False,True)]
        counts=[0,0]
        for i,model in enumerate(models):
            original=model.ops.host
            def host(value, i=i, original=original):
                counts[i]+=1
                return original(value)
            model.ops.host=host
            precharge(model)
        counts[:]=[0,0]
        raw=np.zeros((3,28,9,9),np.float32)
        for t in range(3):
            a,b=[model.step(raw,t*.003) for model in models]
            self.assertEqual(a['mstd'],b['mstd'])
            self.assertTrue(torch.equal(a['mt']['exc_counts'],b['mt']['exc_counts']))
        self.assertEqual(counts[0],counts[1])
        self.assertTrue(models[1].heading_feedback.state['generated'].is_cuda)


if __name__=='__main__': unittest.main()
