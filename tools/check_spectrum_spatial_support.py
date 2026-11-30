"""Direction-only region swaps: local scoring region versus full MSTd input."""
import sys,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from run_spatial_direction_diagnostic import surface
from mstd.v1 import MotionEnergyV1,ArrayOps
from mstd.v1_recording import dump_json,iter_stimulus
from mstd.spatial_direction_readout import v1_features,predict
from mstd.selfmotion import Camera,Motion
from mstd.learned_readout import predict as old_predict,eight_activity,UNITS
from mstd.motion_validity import scores
from mstd.reliability_replay import reduce_fields,replay
from mstd.calibration import file_sha256
from check_learned_heading import load,GATE,model as make_mstd
from run_mt_spatial_controls import register_run

PARENT='experiments/validation/20261123_185218__direction_spectrum_controls__py_rate_cpu__r01'
OLD='experiments/validation/20261123_182039__spatial_direction_diagnostic__py_rate_cpu__r01'
INPUT='input/stimuli/selfmotion/matched_ground_localization__80x80__f000040__dt50ms__v01__t20261123_175838'
BRANCHES=['old_full','spectrum_full','spectrum_inside_old_outside','old_inside_spectrum_outside','gt_inside_spectrum_outside','gt_inside_old_outside','gt_inside_linear_outside','spectrum_inside_linear_outside','spectrum_image_interior_old_border6']

def main():
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/f'{stamp}__spectrum_support_swaps__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    plan=dict(parent=PARENT,seeds=[14001,24001,29003],heading=0,speed_mps=3,frames=40,frame_ms=50,scored=[20,39],v1_delay=4,
        region='Same predeclared geometric ground scoring mask: border6 and valid-ground erosion4. Includes both textured and low-texture ground, not error-selected.',
        outside='Complement of scoring region; includes unscored valid ground/boundaries and other positions. Do not call it all sky or all invalid.',
        diagnostic='GT mask/directions only for region-swap diagnosis, never deployable inference. No training, no amplitude/gate changes.',branches=BRANCHES)
    dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py')
    gate=load(ROOT/GATE);old=load(ROOT/OLD/'candidates.json')['global_context'];spectrum=load(ROOT/PARENT/'candidates.json')['spectrum'];cfg=load(ROOT/PARENT/'mstd_config.json')
    frozen=load(ROOT/PARENT/'freeze.json')['frozen_sources'];assert all(file_sha256(ROOT/name)==sha for name,sha in frozen.items())
    model_hash=file_sha256(ROOT/PARENT/'candidates.json');camera=Camera();motion=Motion(speed_mps=3,heading_deg=0);v1=MotionEnergyV1(80,80,.05,'numpy','cpu');net=make_mstd(ArrayOps(),cfg,80,80)
    summary={};mass={};max_delta=0.
    for seed in plan['seeds']:
        v1.reset();reduced=[];fractions=[]
        for p,im in iter_stimulus(ROOT/INPUT/f's{seed}.dat'):
            raw=v1.step(im,p*.05);x=v1_features(raw).reshape(-1,420);x28=x[:,:84].reshape(-1,3,28).sum(axis=1)
            h=old_predict(gate['direction_readout'],x28);a=eight_activity(h);a/=1+a.sum(axis=1,keepdims=True);keep=(scores(gate,x28)>gate['threshold'])&(np.linalg.norm(h,axis=1)>1e-12)
            linear=np.moveaxis(((a@UNITS)*keep[:,None]).reshape(80,80,2),-1,0);amplitude=np.linalg.norm(linear,axis=0)
            fields=[]
            for m in [old,spectrum]:
                v=predict(m,x).reshape(80,80,2);v=v/np.maximum(np.linalg.norm(v,axis=2,keepdims=True),1e-12);fields.append(np.moveaxis(v,-1,0)*amplitude[None])
            oldfield,specfield=fields;mask,gt=surface(camera,motion,p);unit=np.moveaxis(gt,-1,0);unit=unit/np.maximum(np.linalg.norm(unit,axis=0)[None],1e-12);truth=unit*amplitude[None]
            inside=mask[None];swap=lambda inner,outer:np.where(inside,inner,outer)
            y,x=np.indices((80,80));image_interior=((x>=6)&(x<74)&(y>=6)&(y<74))[None]
            values=[oldfield,specfield,swap(specfield,oldfield),swap(oldfield,specfield),
                swap(truth,specfield) if p>=5 else specfield.copy(),swap(truth,oldfield) if p>=5 else oldfield.copy(),
                swap(truth,linear) if p>=5 else linear.copy(),swap(specfield,linear),np.where(image_interior,specfield,oldfield)]
            delta=max(float(abs(np.linalg.norm(v,axis=0)-amplitude).max()) for v in values);assert delta<1e-12;max_delta=max(max_delta,delta)
            reduced.append(reduce_fields(net,values,[linear]*len(values)))
            if p>=20:fractions.append(float(amplitude[~mask].sum()/max(amplitude.sum(),1e-12)))
        rows=replay(net,reduced,.05);folder=out/f's{seed}';folder.mkdir()
        with (folder/'estimates.jsonl').open('x',encoding='utf-8') as f:
            for p,states in enumerate(rows):f.write(json.dumps(dict(frame=p,center_frame=p-4,branches=dict(zip(BRANCHES,states))))+'\n')
        result={}
        for j,key in enumerate(BRANCHES):
            stable=[r[j] for r in rows[20:]];valid=[r for r in stable if r['valid']]
            result[key]=dict(frames=20,valid_frames=len(valid),candidate_mae=float(np.mean([abs(r['candidate_deg']) for r in stable])),
                formal_mae=float(np.mean([abs(r['alpha_x_deg']) for r in valid])) if valid else None,
                radial_score=float(np.mean([r['validity']['winner_template_score'] for r in stable])),uniform_score=float(np.mean([r['validity']['uniform_score'] for r in stable])),
                geometry_excess=float(np.mean([r['validity']['geometry_excess'] for r in stable])),geometry_rejected=sum('geometry_excess' in r['validity']['rejected_by'] for r in stable))
        summary[str(seed)]=result;mass[str(seed)]=float(np.mean(fractions));print('[swap]',seed,'completed',flush=True)
    aggregate={key:dict(frames=60,valid_frames=sum(r[key]['valid_frames'] for r in summary.values()),candidate_mae=float(np.mean([r[key]['candidate_mae'] for r in summary.values()])),
        geometry_excess=float(np.mean([r[key]['geometry_excess'] for r in summary.values()]))) for key in BRANCHES}
    assert model_hash==file_sha256(ROOT/PARENT/'candidates.json');assert all(file_sha256(ROOT/name)==sha for name,sha in frozen.items())
    dump_json(out/'summary.json',dict(by_seed=summary,aggregate=aggregate,outside_amplitude_fraction=mass));dump_json(out/'verification.json',dict(no_training=True,amplitude_max_delta=max_delta,frozen_sources_unchanged=True,candidate_sha256=model_hash))
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',parent_run_ids=[Path(PARENT).name],stimulus_ids=[Path(INPUT).name],input_paths=[INPUT],input_sha256=file_sha256(ROOT/INPUT/'manifest.json'),notes='Only same-amplitude direction swaps inside/outside predeclared scoring region; no new models or thresholds; GT geometry for diagnosis only.'))
    print(json.dumps(dict(output=str(out),aggregate=aggregate,outside_amplitude_fraction=mass),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
