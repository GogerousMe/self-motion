"""Paired feature sampling experiment; independent offline supervision only."""
import sys,time,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.local_structure_readout import features
from mstd.spatial_relation_readout import factor_features
from mstd.v1 import MotionEnergyV1
from mstd.v1_recording import dump_json,iter_stimulus
from mstd.calibration import file_sha256
from train_full_support_relations import fit
from check_learned_heading import load
from run_mt_spatial_controls import register_run
BASE='experiments/validation/20261123_211957__texture_diversity_fit__py_rate_cpu__r01'


def main():
    started=time.monotonic();stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'experiments/validation'/f'{stamp}__local_structure_fit__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    plan=dict(base=BASE,validation_profile='local_structure',training_seeds=[30001,30002,36001,36002,36003,36004,36005,36006],
        fresh_validation_seeds=[39001,39002,39003,39004],models=['pooled_refit','native_refit'],
        features='Same5offsets, same435 factorized spectra and relative energies; pooled5x5 versus native point samples',
        architecture='435-32-tanh-2, same RNG1734 and random parameters; normalization fitted on training features only for each sampling',
        objective='Same point-direction loss +.05 length anchor +L2.0001; LBFGS200 each, no relation/moment loss',
        samples=100800,training_frames=[12,16,20],v1_center_delay=4,
        labels='Identical archived8-texture targets, role weights, case/frame/positions; weak unknown-region teacher frozen from old run',
        limitations='Native5 has5x5 support versus9x9 pooled union; no claim to isolate averaging from support width, or retain full raw9x9',
        inference='Only V1 and frozen weights; no RGB/GT/pose/region/velocity inputs, no GT selection; amplitude/gate/MSTd frozen',
        regressions='9 known+7,9 failed35002,original14001/24001/29003; historical8-texture weights retained as baseline',
        acceptance=dict(local_bin_mae=22.5,direction_coverage=.95,heading_valid_fraction=.95,heading_gap_to_same_model_oracle=1,static_false_publications=0),
        selection='Single predeclared native candidate plus paired pooled refit; weights frozen before39000 scoring, no tuning')
    dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');shutil.copy2(ROOT/'src/mstd/local_structure_readout.py',out/'sampling_source_snapshot.py')
    prior=ROOT/BASE;fr=load(prior/'freeze.json');assert file_sha256(prior/'training_data.npz')==fr['training_data_sha256'] and file_sha256(prior/'models.json')==fr['model_sha256']
    frozen=dict(fr['frozen_sources']);frozen[BASE+'/models.json']=fr['model_sha256'];frozen['src/mstd/local_structure_readout.py']=file_sha256(ROOT/'src/mstd/local_structure_readout.py');frozen['tools/train_full_support_relations.py']=file_sha256(ROOT/'tools/train_full_support_relations.py')
    assert all(file_sha256(ROOT/n)==sha for n,sha in frozen.items());dump_json(out/'frozen_sources.json',frozen)
    dump_json(out/'seed_registration.json',dict(registered_before_extraction_and_training=True,train=plan['training_seeds'],holdout=plan['fresh_validation_seeds']))
    a=np.load(prior/'training_data.npz');pooled=a['features'];y=a['targets'];w=a['weights'];ids=a['case_ids'];indices=a['frame_center_xy'];native=np.empty_like(pooled)
    sources=load(prior/'training_sources.json');v1=MotionEnergyV1(80,80,.05,'numpy','cpu');delta=0.;seen=np.zeros(len(y),bool)
    for ci,s in enumerate(sources):
        dat=ROOT/s['path'];assert file_sha256(dat)==s['sha256'];v1.reset()
        for p,im in iter_stimulus(dat,max_frames=21):
            raw=v1.step(im,p*.05);which=np.flatnonzero((ids==ci)&(indices[:,0]==p))
            if not len(which):continue
            xy=indices[which,2:4];reconstructed=factor_features(features(raw,xy,'pooled5'));delta=max(delta,float(abs(reconstructed-pooled[which]).max()))
            native[which]=factor_features(features(raw,xy,'native5')).astype('f4');seen[which]=True
        if (ci+1)%12==0:print('[local structure data]',ci+1,'/',len(sources),flush=True)
    assert seen.all() and delta<1e-5 and native.shape==pooled.shape==(100800,435)
    np.savez_compressed(out/'native_training_features.npz',features=native)
    dump_json(out/'preflight.json',dict(samples=len(y),same_positions_targets_roles_weights=True,all_samples_reconstructed=True,pooled_feature_reconstruction_max_delta=delta,
        native_pooled_mean_absolute_delta=float(abs(native-pooled).mean()),training_data_sha256=fr['training_data_sha256']))
    empty=np.empty((0,2),dtype=int);weights=np.empty(0);models={}
    for key,x,sampling in [('pooled_refit',pooled,'pooled5'),('native_refit',native,'native5')]:
        m=fit(x,y,w,empty,weights,0.,key);m['input_sampling']=sampling;m['role']='experimental_local_structure_direction_readout';models[key]=m;dump_json(out/'models_partial.json',models)
    dump_json(out/'models.json',models);assert all(file_sha256(ROOT/n)==sha for n,sha in frozen.items())
    dump_json(out/'freeze.json',dict(model_sha256=file_sha256(out/'models.json'),frozen_sources=frozen,training_data_sha256=fr['training_data_sha256'],native_features_sha256=file_sha256(out/'native_training_features.npz'),fresh_validation_seeds=plan['fresh_validation_seeds'],no_holdout_selection=True))
    dump_json(out/'completion.json',dict(complete=True,wall_seconds=time.monotonic()-started,samples=len(y),paired_random_initialization=True))
    artifact=load(prior/'artifact.json');register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',parent_run_ids=[Path(BASE).name],stimulus_ids=artifact['stimulus_ids'],input_paths=artifact['input_paths'],input_sha256=file_sha256(prior/'training_sources.json'),notes='Same V1/100800positions/labels/weights and435-32 network, paired random initialization LBFGS200. Existing pooled5x5 versus native5 sampler. No GT inference, no other layer edits.'))
    print('OUTPUT',out,flush=True)


if __name__=='__main__':main()
