"""Project-local storage for stage 4.7. Run from the code root."""
import csv
import hashlib
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
from contextlib import contextmanager

ROOT=Path.cwd()
CODE=Path(__file__).resolve().parents[1]
ROAD=CODE/'configs/airsim/road090_continuous_v01.json'


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):
            h.update(b)
    return h.hexdigest()


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def dump(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def code_inputs():
    paths=[ROAD,CODE/load(ROAD)['route']['settings']]
    paths.extend(CODE/'tools'/n for n in ('continuous_air_common_v01.py','collect_continuous_v01.py',
        'collect_airsim_heading.py','survey_airsim_road.py','validate_airsim_capture.py','replay_continuous_v01.py',
        'score_cadence_v1_v01.py','prototypes/dual_planar_v01.py','prototypes/continuous_planar_v01.py',
        'prototypes/planar_motion_v01.py','prototypes/yaw_axis_reliability_v01.py',
        'prototypes/yaw_spatial_consistency_v01.py','prototypes/neural_yaw_analytic_repair_v01.py'))
    paths.extend(CODE/'src/mstd'/n for n in ('v1.py','constraint_direction_readout.py'))
    if (CODE/'stage47_manifest.json').exists():
        paths.append(CODE/'stage47_manifest.json')
    if (ROOT/'exports/stage47_v01.zip').is_file():
        paths.append(ROOT/'exports/stage47_v01.zip')
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


@contextmanager
def artifact(out,kind,parents,inputs,note):
    index=ROOT/'experiments/registry.csv'
    with index.open(encoding='utf-8-sig',newline='') as f:
        keys=csv.DictReader(f).fieldnames
    if not {'id','kind','path','status','parent_run_ids','notes'}<=set(keys):
        raise ValueError('unexpected registry')
    out.mkdir(parents=True,exist_ok=False)
    record=dict(schema='mstd-artifact-v1',id=out.name,kind=kind,status='failed',parent_run_ids=parents,
                stimulus_ids=[],input_paths=list(inputs),input_sha256=inputs,notes=note)
    try:
        yield
        record['status']='completed'
    finally:
        dump(out/'artifact.json',record)
        dump(out/'checksums.json',{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*')
                                   if p.is_file() and p!=out/'checksums.json'})
        row=dict(id=out.name,kind=kind,path=out.relative_to(ROOT).as_posix(),status=record['status'],
                 parent_run_ids=';'.join(parents),notes=note)
        with index.open('a',encoding='utf-8',newline='') as f:
            csv.DictWriter(f,keys).writerow({k:row.get(k,'') for k in keys})
