"""Fit one additive motion detector on independent cached training features.

Labels are motion/static only. No direction-error, heading, depth, seed or
displacement column enters the feature vector. Calibration never reads test.
"""
import argparse,sys,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.motion_rescue import temporal_maps,RESCUE_FEATURES,rescue_decision
from mstd.direction_reliability import FEATURES
from mstd.readout_pooling import SpatialReadoutPool
from mstd.v1 import ArrayOps
from mstd.localization import sample_field
from mstd.motion_validity import fit_logistic
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json
from run_residual_entry_controls import load
from run_mt_spatial_controls import register_run

TRAIN='experiments/validation/20261119_183756_459__reliability_collect_train__py_rate_cpu__r01'
CAL='experiments/validation/20261119_184208_942__reliability_collect_calibration__py_rate_cpu__r01'

def dataset(folder):
    meta=load(folder/'sample_metadata.json');protocol=load(folder/'protocol.json');a=np.load(folder/'samples.npz');assert meta['feature_names']==FEATURES
    assert protocol['source_hashes']['src/mstd/direction_reliability.py']==file_sha256(ROOT/'src/mstd/direction_reliability.py')
    manifest=ROOT/protocol['manifest'];assert file_sha256(manifest)==protocol['manifest_sha256']
    x=a['x'];ids=a['case_id'];pos=a['position'];extra=np.zeros((len(x),3));labels=np.array([not meta['cases'][int(i)]['static'] for i in ids],dtype=float)
    for c in meta['cases']:
        idx=np.flatnonzero(ids==c['index'])
        if not len(idx):continue
        dat=manifest.parent/c['stimulus'];assert file_sha256(dat)==c['stimulus_sha256']
        images=np.memmap(dat,dtype='u1',offset=25,mode='r',shape=(40,c['height'],c['width']));pool=SpatialReadoutPool(ArrayOps(),c['width'],c['height'],2)
        for frame in np.unique(pos[idx,0]).astype(int):
            selected=idx[pos[idx,0]==frame];center=max(0,frame-4)
            maps=temporal_maps(images[center],images[max(0,center-1)],images[max(0,center-3)],pool)
            extra[selected]=sample_field(maps,pos[selected,1:3])
        images._mmap.close()
    return np.concatenate([x,extra],axis=1),labels,ids,a['displacement'],meta

def class_case_weights(y,ids):
    w=np.zeros(len(y),float)
    for value in [0,1]:
        cases=np.unique(ids[y==value])
        if not len(cases):raise ValueError('motion and static samples required')
        for c in cases:
            take=(ids==c)&(y==value);w[take]=.5/len(cases)/take.sum()
    return w

def main():
    p=argparse.ArgumentParser();p.add_argument('--export-name');args=p.parse_args()
    if args.export_name and (not args.export_name.replace('_','').isalnum() or not args.export_name.islower()):p.error('lowercase ASCII model name required')
    gate=load(ROOT/'configs/readouts/motion_gate_v01.json');threshold=gate['threshold']
    xt,yt,it,_,tm=dataset(ROOT/TRAIN);xc,yc,ic,disp,cm=dataset(ROOT/CAL)
    ts={c['seed'] for c in tm['cases']};cs={c['seed'] for c in cm['cases']};assert not ts&cs and not (ts|cs)&{13001,13002,13003}
    eligible=(xt[:,1]>=.02)&(xt[:,2]<=threshold);rng=np.random.default_rng(7341);chosen=[]
    for identity in np.unique(it[eligible]):
        idx=np.flatnonzero(eligible&(it==identity));chosen.extend(rng.choice(idx,min(len(idx),1024),replace=False))
    chosen=np.array(chosen);classifier=fit_logistic(xt[chosen],yt[chosen],class_case_weights(yt[chosen],it[chosen]),.01,max_iterations=40)
    model=dict(schema='mstd-additive-motion-rescue-v1',feature_names=RESCUE_FEATURES,classifier=classifier,threshold=.5,min_original_strength=.02,
      policy='legacy_or_temporal_rescue',legacy_gate_sha256=file_sha256(ROOT/'configs/readouts/motion_gate_v01.json'),
      target='local observed motion vs identical static, NOT direction correctness',training_seeds=sorted(ts),calibration_seeds=sorted(cs),
      threshold_rule='fixed0.5 before fitting; not tuned on seed13001 or KITTI',time='image center p-4 and p-5/p-7; no future images',
      feature_source_sha256=file_sha256(ROOT/'src/mstd/motion_rescue.py'),preservation='old accepted mask OR learned changed-image rescue, never subtract old outputs')
    propose,prob=rescue_decision(model,xc);old=(xc[:,2]>threshold)&(xc[:,0]>1e-12);strong=xc[:,1]>=.02;added=(~old)&strong&propose
    metrics=dict(calibration_samples=len(yc),eligible_training_samples=len(chosen),motion_recovered=int((added&(yc==1)).sum()),static_added=int((added&(yc==0)).sum()),
       prior_strong_motion_coverage=float((old[yc==1]&strong[yc==1]).mean()),new_strong_motion_coverage=float(((old|added)[yc==1]&strong[yc==1]).mean()),
       recovery_among_old_rejected_strong_motion=float(added[(~old)&strong&(yc==1)].mean()),
       legacy_retention=1.,training_and_calibration_disjoint=True,test_used_for_fitting=False,not_a_heading_acceptance=True)
    assert metrics['static_added']==0
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19];out=ROOT/'experiments/validation'/f'{stamp}__motion_rescue_fit__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    dump_json(out/'model.json',model);dump_json(out/'calibration_metrics.json',metrics)
    dump_json(out/'protocol.json',dict(train=TRAIN,calibration=CAL,features=RESCUE_FEATURES,fit_eligible='old rejected AND original strength>=0.02',static_guard='no addition when aligned image delta1 and delta3 both zero',ridge=.01,seed=7341,max_samples_case=1024,training_labels='case static flag only; no direction-error label',source_hashes={f:file_sha256(ROOT/f) for f in ['src/mstd/motion_rescue.py','src/mstd/direction_reliability.py','src/mstd/motion_validity.py']}))
    shutil.copy2(__file__,out/'trainer_snapshot.py')
    if args.export_name:
        path=ROOT/'configs/readouts'/(args.export_name+'.json');cfgpath=ROOT/'configs'/('model_'+args.export_name+'.json')
        if path.exists() or cfgpath.exists():raise FileExistsError('versioned export already exists')
        shutil.copyfile(out/'model.json',path);cfg=load(ROOT/'configs/model_constraint_residual_reliable_v01.json')
        cfg['mt_direction_readout'].update(rescue_enabled=True,rescue_path=path.relative_to(ROOT).as_posix(),rescue_sha256=file_sha256(path));cfg['monitors']['mt_motion_rescue']=True
        dump_json(cfgpath,cfg);dump_json(out/'export.json',dict(model=path.relative_to(ROOT).as_posix(),config=cfgpath.relative_to(ROOT).as_posix(),sha256=file_sha256(path),promoted=False))
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',parent_run_ids=[Path(TRAIN).name,Path(CAL).name],stimulus_ids=[],input_paths=[TRAIN,CAL],input_sha256=file_sha256(out/'model.json'),notes='Single fixed logistic motion rescue trained only12001/12002, calibrated14001/14002; additive legacy-preserving with causal image-change guard, no heading/test tuning; not promoted.'))
    print(json.dumps(dict(output=out.relative_to(ROOT).as_posix(),calibration=metrics),indent=2),flush=True)

if __name__=='__main__':main()
