"""Frozen confidence on existing KITTI04 V1, including repeated-image control."""
import argparse,json,sys,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from check_learned_heading import load,GATE,model
from mstd.direction_reliability import observable_fields,confidence
from mstd.reliability_replay import reduce_fields,replay
from mstd.v1 import ArrayOps
from mstd.v1_recording import iter_raw,raw_info,dump_json
from mstd.calibration import file_sha256
from mstd.mstd import DynamicsConfig
from mstd.localization import projected_activity
from mstd.projection import load_projection
from run_direction_reliability_study import BRANCHES,frame_heading_scores
from run_heading_weight_controls import summarize
from run_mt_spatial_controls import register_run

SOURCES=dict(dynamic='experiments/validation/20261109_234047__kitti04_f000153_f000232_160x48_f000080__py_spike_cuda__s0043__r01',
    static='experiments/validation/20261116_145631__kitti04_static193_160x48_f000080__py_spike_cuda__s0043__r01')

def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);args=p.parse_args()
    study=args.study if args.study.is_absolute() else ROOT/args.study;freeze=load(study/'freeze.json');checkpoint=load(study/'confidence.json')
    if file_sha256(study/'confidence.json')!=freeze['confidence_sha256'] or file_sha256(ROOT/GATE)!=freeze['gate_sha256']:raise ValueError('frozen checkpoint mismatch')
    gate=load(ROOT/GATE);freeze_sha=file_sha256(study/'freeze.json');projection=load_projection(ROOT/'configs/v1_projection.json')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19]
    out=ROOT/'experiments/validation'/f'{stamp}__direction_reliability_kitti04__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    dump_json(out/'protocol.json',dict(study=study.relative_to(ROOT).as_posix(),confidence_sha256=freeze['confidence_sha256'],freeze_sha256=freeze_sha,
        selected_application=freeze['selected_application'],fitting=False,sources=SOURCES,
        caveat='No dense flow GT; GT pose for dynamic heading only; complete repeated-image sequence for static false publication',
        timing='Native saved V1 frame indices; image contrast uses past center i-4; original heading reference retained'))
    summary={}
    for label,source in SOURCES.items():
        folder=ROOT/source;meta=raw_info(folder/'monitors/v1');cfg=load(folder/'model_config.json')
        cfg=dict(cfg,mstd_dynamics=cfg.get('mstd_dynamics',vars(DynamicsConfig())))
        if meta['provenance']['config']!=gate['feature_signature']['v1_config']:raise ValueError('V1 profile mismatch')
        datname=Path(cfg['input']['path'].replace('\\','/')).name
        matches=list((ROOT/'input/stimuli/natural/kitti').glob('*/'+datname))
        if len(matches)!=1:raise ValueError('unique stimulus required')
        dat=matches[0]
        if file_sha256(dat)!=meta['provenance']['stimulus_sha256']:raise ValueError('V1/stimulus mismatch')
        pixels=np.memmap(dat,mode='r',dtype='u1',offset=25,shape=(meta['frames'],meta['height'],meta['width']))
        if label=='dynamic':
            sm=load(dat.with_suffix('.dat.json'));truth=[json.loads(s) for s in (dat.parent/sm['truth_file']).read_text().splitlines()]
        network=model(ArrayOps(),cfg,meta['width'],meta['height']);reduced=[];samples={}
        for i,raw in enumerate(iter_raw(folder/'monitors/v1')):
            features,field,mask=observable_fields(raw,pixels[max(i-4,0)],gate);prob=confidence(checkpoint,features)
            part=frame_heading_scores(network,field,mask,prob)
            _,old=projected_activity(raw,projection,cfg['spiking']['input_weight']);units=np.column_stack((np.cos(projection.directions_rad),np.sin(projection.directions_rad)))
            oldfield=np.einsum('dyx,dc->cyx',old,units,optimize=True)
            extra=reduce_fields(network,[oldfield],[oldfield]);part={key:np.concatenate([value,extra[key]],axis=0) for key,value in part.items()};reduced.append(part)
            if i in (25,49,70):samples[f'f{i:03d}_confidence']=prob.astype('f4');samples[f'f{i:03d}_mask']=mask;samples[f'f{i:03d}_features']=features.astype('f4')
        states=replay(network,reduced,meta['frame_interval_s']);branches=BRANCHES+['old_continuous'];rows=[]
        for i,state in enumerate(states):rows.append(dict(frame=i,gt_heading_deg=truth[i]['expected_heading_deg'] if label=='dynamic' else None,
            branches={b:s for b,s in zip(branches,state)}))
        target=out/label;target.mkdir();np.savez_compressed(target/'sample_maps.npz',**samples)
        with (target/'estimates.jsonl').open('x',encoding='utf-8') as f:
            for row in rows:f.write(json.dumps(row,allow_nan=False)+'\n')
        summary[label]={b:summarize(rows,b,label=='dynamic') for b in branches};dump_json(target/'summary.json',summary[label])
        print('[KITTI]',label,summary[label],flush=True)
    if file_sha256(study/'freeze.json')!=freeze_sha:raise ValueError('freeze changed during KITTI evaluation')
    dump_json(out/'summary.json',summary);shutil.copy2(__file__,out/'tool_snapshot.py')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',parent_run_ids=[study.name]+[Path(s).name for s in SOURCES.values()],
        stimulus_ids=[],input_paths=list(SOURCES.values()),input_sha256=freeze['confidence_sha256'],notes='Frozen real-domain evaluation, no pose/flow truth input; no test retuning.'))
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
