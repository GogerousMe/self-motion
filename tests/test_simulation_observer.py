import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from mstd.calibration import write_stimulus
from mstd.model import model_config
from mstd.simulation import simulate

PROJECTION = str(Path(__file__).resolve().parents[1]/'configs/v1_projection.json')


class SimulationObserverTests(unittest.TestCase):
    def test_passive_observer_preserves_native_outputs_and_spike_recording(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'input.dat'
            write_stimulus(source,19,19,[np.full((19,19),100,dtype='u1').tobytes()]*3)
            settings = model_config(dict(input=dict(path=str(source)),projection_config=PROJECTION,
                mt_backend='python_spiking',mt_radius=0,frame_ms=2,progress_every=0,
                backend='numpy',device='cpu',monitors=dict(spikes=True)))
            settings['output'] = str(root/'reference')
            simulate(settings)
            calls = []
            def factory(model):
                def observe(tick,timestamp,events):
                    calls.append((tick,timestamp))
                    events['exc'] *= 0
                return observe
            settings['output'] = str(root/'observed')
            simulate(settings,spike_observer_factory=factory)
            self.assertEqual(len(calls),6)
            self.assertEqual((root/'reference/estimates.jsonl').read_bytes(),(root/'observed/estimates.jsonl').read_bytes())
            for path in (root/'reference/monitors').rglob('*.f32'):
                relative = path.relative_to(root/'reference')
                self.assertEqual(path.read_bytes(),(root/'observed'/relative).read_bytes())
            event_files = list((root/'reference/monitors/spikes').glob('*.events'))
            self.assertEqual(len(event_files),3)
            for path in event_files:
                self.assertEqual(path.read_bytes(),(root/'observed/monitors/spikes'/path.name).read_bytes())

    def test_factory_requires_spiking_backend(self):
        with self.assertRaises(ValueError):
            simulate(model_config(),spike_observer_factory=lambda model:None)


if __name__=='__main__':
    unittest.main()
