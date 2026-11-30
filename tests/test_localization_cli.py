import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from mstd.calibration import file_sha256,write_stimulus

ROOT = Path(__file__).resolve().parents[1]


class LocalizationCLITests(unittest.TestCase):
    def test_bom_manifest_with_non_ascii_filenames_runs_preflight(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)/'输入'
            folder.mkdir()
            stimulus = folder/'纹理.dat'
            truth = folder/'真值.jsonl'
            write_stimulus(stimulus,19,19,[bytes(19*19)]*24)
            truth.write_text('{}\n'*24,encoding='utf-8')
            manifest = folder/'manifest.json'
            manifest.write_text(json.dumps(dict(id='test',frozen_config=str(ROOT/'configs/model_python_spiking_feedback32_v01.json'),
                cases=[dict(name='test',phase=1,kind='translation',stimulus=stimulus.name,
                            stimulus_sha256=file_sha256(stimulus),truth=truth.name)]),ensure_ascii=False),encoding='utf-8-sig')
            process = subprocess.run([sys.executable,str(ROOT/'tools/run_layer_localization.py'),
                '--manifest',str(manifest),'--phase','1','--backend','numpy','--device','cpu','--plan-only'],
                check=False,capture_output=True,text=True,encoding='utf-8')
            self.assertEqual(process.returncode,0,process.stderr)
            plan = json.loads(process.stdout)
            self.assertEqual(plan['cases'][0]['stimulus'],stimulus.name)


if __name__=='__main__':
    unittest.main()
