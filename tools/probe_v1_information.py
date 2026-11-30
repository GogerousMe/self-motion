"""Fixed-position information audit. No learning and no production model edit."""
import sys,time,shutil,json
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.v1 import MotionEnergyV1,ArrayOps,GAUSS,DIFF
from mstd.v1_tensor_probe import TensorProbe,motion,EXPONENTS
from mstd.v1_recording import dump_json,iter_stimulus
from mstd.calibration import file_sha256
from mstd.spatial_relation_readout import head_from_v1
from localize_ground_error import angular,corner
from run_mt_spatial_controls import register_run
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
PARENT='experiments/validation/20261123_222240__local_structure_eval__py_rate_cpu__r01'
REF='outputs/comparisons/localization/20261123_223446__local_structure__v01'
METHODS=['historical8','pooled_refit','native_refit','signed_center','signed_patch9','rates_center','rates_patch9']


def kernels():
    op=ArrayOps();result={}
    for n in [9,13]:
        g=op.correlate(np.eye(n),GAUSS,-1);t=np.arange(n)-(n//2);row={}
        for order in range(4):
            k=op.correlate(g,DIFF[order],-1)[:,n//2] if order else g[:,n//2]
            row[str(order)]=dict(weights=k.tolist(),moments=[float(k@(t**j)) for j in range(4)])
        result[str(n)]=row
    return result


def main():
    started=time.monotonic();stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'experiments/validation'/f'{stamp}__v1_information_probe__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    parent=ROOT/PARENT;reference=ROOT/REF;oldfreeze=load(parent/'freeze.json');models=load(parent/'models.json')
    plan=dict(parent=PARENT,reference=REF,learning=False,production_changes=False,seed=41002,
        controls='24 random-texture uniform translations:8angles x .125/.5/1px/frame; identical9input frames, no extra V1 history',
        target='All9known35002conditions atprocessed30/center26, identical archived22..30window',
        primary_subset='Both image methods<10deg, FBconsistency>=.75,magnitude>.01, AND frozen historical8 error>22.5deg; offline diagnosis ONLY',
        reported_subsets=['allGTdefined','both_image_good','historical8_wrong_on_good','native5_wrong_on_good','gate_kept','gate_deleted','horizontal_component'],
        recovery='Actual28channel cubic steering matrix, signed pseudo-inverse, rate magnitude recovery via all512 global-sign-equivalent candidates; no GT choice',
        flow_probe='Six third-derivative constant-flow equations, radius0 or4, ridge1e-6*trace; same parameters for all inputs',
        limitations='Local constant-flow equations need not hold for nonuniform perspective flow. Decoder failure cannot prove V1 has no information.',
        temporal_audit='Impulse kernels9vs13 and static spatial/linear temporal ramps; read-only operator checks, no V1 fix',
        no_heading_score='No newMSTd run or full-field acceptance, no GT runtime selection, no changed amplitude/gate/readout threshold')
    dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');shutil.copy2(ROOT/'src/mstd/v1_tensor_probe.py',out/'probe_source_snapshot.py')
    frozen=dict(oldfreeze['frozen_sources']);frozen[PARENT+'/models.json']=file_sha256(parent/'models.json');frozen[REF+'/matched_image_reference.npz']=file_sha256(reference/'matched_image_reference.npz')
    assert all(file_sha256(ROOT/p)==v for p,v in frozen.items());dump_json(out/'frozen_sources.json',frozen)
    probe=TensorProbe();temporal=kernels();dump_json(out/'temporal_kernels.json',temporal)
    model=MotionEnergyV1(80,80);lookup={e:i for i,e in enumerate(EXPONENTS)}
    controls={}
    for name in ['static_spatial_ramp','linear_temporal_ramp']:
        model.reset()
        for i in range(9):
            im=np.broadcast_to((3*np.arange(80)+5).astype('u1')[None],(80,80)).copy() if name=='static_spatial_ramp' else np.full((80,80),120+2*i,dtype='u1')
            stages=model.step(im,i*.05,True)
        t=probe.linear(np.moveaxis(stages['linear'][0],0,-1));roi=t[12:68,12:68]
        controls[name]=dict(tensor_component_means={str(e):float(roi[...,j].mean()) for j,e in enumerate(EXPONENTS)},
            rates_mean=float(stages['rates'][0,:,12:68,12:68].mean()),ideal_mixed_or_third_time_derivative=0.)
    expected_xtt=temporal['9']['2']['moments'][0]*(3/255)*sum(GAUSS)**2
    expected_ttt=temporal['9']['3']['moments'][1]*(2/255)*sum(GAUSS)**2
    controls['expected_leak']=dict(xtt=expected_xtt,ttt=expected_ttt)
    assert abs(controls['static_spatial_ramp']['tensor_component_means']['(1, 0, 2)']-expected_xtt)<1e-7
    assert abs(controls['linear_temporal_ramp']['tensor_component_means']['(0, 0, 3)']-expected_ttt)<1e-7
    dump_json(out/'ramp_controls.json',controls)
    rng=np.random.default_rng(41002);base=cv2.GaussianBlur(rng.integers(0,256,(120,120),dtype='u1'),(3,3),.6)[20:100,20:100];validation=[]
    for speed in [.125,.5,1.]:
        for angle in range(0,360,45):
            d=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])*speed;model.reset()
            for i in range(9):
                dx,dy=(i-4)*d;im=cv2.warpAffine(base,np.array([[1,0,dx],[0,1,dy]],dtype='f4'),(80,80),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101);stages=model.step(im,i*.05,True)
            signed=probe.linear(np.moveaxis(stages['linear'][0],0,-1));recovered,error=probe.rates(np.moveaxis(stages['rates'][0],0,-1))
            mask=np.zeros((80,80),bool);ratio,contrast=corner(base);mask[12:68,12:68]=True;mask&=(ratio>=.02)&(contrast>=5)
            values={}
            for name,t in [('signed',signed),('rates',recovered)]:
                for radius in [0,4]:
                    f,q=motion(t,radius);values[name+('_center' if radius==0 else '_patch9')]=float(angular(f,d)[mask].mean())
            validation.append(dict(speed=speed,angle=angle,n=int(mask.sum()),errors=values,phase_error_median=float(np.median(error[mask]))))
            if len(validation)%8==0:print('[probe self-validation]',len(validation),'/24',flush=True)
    dump_json(out/'self_validation.json',validation)
    self_pass={name:all(r['errors'][name]<=22.5 for r in validation) for name in ['signed_center','signed_patch9','rates_center','rates_patch9']}
    frozen_samples=np.load(reference/'matched_image_reference.npz')['values'];reference_json=load(reference/'matched_image_reference.json')
    assert frozen_samples.shape[1]==15
    records=[];cases=[];zero=[];prediction_delta=0.
    for r in load(parent/'summary.json'):
        c=r['case']
        if c['split']!='regression_texture':continue
        folder=parent/c['name'];a=np.load(folder/'frame30.npz');dat=ROOT/c['stimulus'];assert file_sha256(dat)==c['sha256'];model.reset()
        for p,im in iter_stimulus(dat,max_frames=31):stages=model.step(im,p*.05,True)
        pred=head_from_v1(models['historical8'],stages['rates']);prediction_delta=max(prediction_delta,float(abs(pred-a['historical8']).max()))
        signed=probe.linear(np.moveaxis(stages['linear'][0],0,-1));recovered,phase_error=probe.rates(np.moveaxis(stages['rates'][0],0,-1))
        signed_norm=np.linalg.norm(signed,axis=-1);recovered_norm=np.linalg.norm(recovered,axis=-1);active=(signed_norm>1e-14)&(recovered_norm>1e-14)
        cosine=np.divide(abs(np.sum(signed*recovered,axis=-1)),signed_norm*recovered_norm,out=np.zeros((80,80)),where=active)
        flows={};qualities={}
        for name,t in [('signed',signed),('rates',recovered)]:
            for radius in [0,4]:
                key=name+('_center' if radius==0 else '_patch9');flows[key],qualities[key]=motion(t,radius)
        rows=frozen_samples[frozen_samples[:,0]==c['index']];x=rows[:,1].astype(int);y=rows[:,2].astype(int)
        errors=np.column_stack([angular(a[k],a['gt'])[y,x] for k in METHODS[:3]]+[angular(flows[k],a['gt'])[y,x] for k in METHODS[3:]])
        np.testing.assert_allclose(errors[:,:3],rows[:,12:15],atol=1e-9)
        q=qualities['rates_patch9'];values=np.column_stack([rows[:,:10],active[y,x],cosine[y,x],phase_error[y,x],q['eigen_ratio'][y,x],q['residual'][y,x],rows[:,10:12],errors])
        records.append(values);cases.append(dict(index=c['index'],heading=c['heading'],speed=c['speed'],seed=c['seed'],path=c['stimulus'],sha256=c['sha256'],n=len(rows)))
        np.savez_compressed(out/(c['name']+'__frame30.npz'),input=a['input'],gt=a['gt'],defined=a['defined'],amplitude=a['amplitude'],region=a['region'],phase_error=phase_error,tensor_cosine=cosine,tensor_active=active,**flows)
        print('[fixed information case]',len(cases),'/9',flush=True)
    assert len(cases)==9 and prediction_delta<1e-10
    v=np.concatenate(records);err=v[:,17:];good=(v[:,15]<10)&(v[:,16]<10)&(v[:,8]>=.75)&(v[:,9]>.01)
    subsets=dict(all_defined=np.ones(len(v),bool),both_image_good=good,historical_wrong_good=good&(err[:,0]>22.5),native_wrong_good=good&(err[:,2]>22.5),
        historical_correct_good=good&(err[:,0]<=22.5),gate_kept=v[:,4]>0,gate_deleted=v[:,4]==0,horizontal_component=abs(v[:,5])>=.2,
        core=v[:,3]==1,outside_core=v[:,3]!=1,observably_conditioned=v[:,13]>=.01)
    stats={}
    for name,mask in subsets.items():
        act=mask&(v[:,10]>0)
        stats[name]=dict(n=int(mask.sum()),errors={key:dict(mae=float(err[mask,j].mean()) if mask.any() else None,within22p5_fraction=float((err[mask,j]<=22.5).mean()) if mask.any() else None) for j,key in enumerate(METHODS)},
            nonzero_tensor_n=int(act.sum()),coefficient_cosine_median=float(np.median(v[act,11])) if act.any() else None,
            coefficient_cosine_min=float(v[act,11].min()) if act.any() else None,phase_error_p99=float(np.percentile(v[act,12],99)) if act.any() else None,
            coefficient_reconstruction_fraction=float((v[act,11]>.9999).mean()) if act.any() else None)
    columns=['case_index','x','y','region','gate_kept','gt_unit_x','tensor_ratio','contrast','fb_consistent_fraction','fb_magnitude','tensor_active','tensor_cosine','phase_error','flow_eigen_ratio','flow_residual','image_lk_error','image_fb_error']+METHODS
    np.savez_compressed(out/'fixed_samples.npz',values=v);dump_json(out/'sample_columns.json',columns);dump_json(out/'cases.json',cases)
    dump_json(out/'summary.json',dict(subsets=stats,self_validation_pass=self_pass,self_validation_max={k:max(r['errors'][k] for r in validation) for k in self_pass},
        archived_prediction_max_delta=prediction_delta,basis_condition=float(np.linalg.cond(probe.matrix[probe.rows])),selected_channels=probe.rows.tolist(),
        phase_recovery='global sign/gain only; algebraic512 candidates, no GT consulted',actual_model_changed=False))
    assert all(file_sha256(ROOT/p)==v for p,v in frozen.items());dump_json(out/'completion.json',dict(complete=True,wall_seconds=time.monotonic()-started,fixed_cases=9,controls=24,learning=False))
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',parent_run_ids=[Path(PARENT).name,Path(REF).name],stimulus_ids=load(parent/'artifact.json')['stimulus_ids'],input_paths=[PARENT,REF],input_sha256=file_sha256(reference/'matched_image_reference.npz'),notes='Read-only V1 signed/rate cubic-tensor information audit, exact fixed locations and9frame window. Independent24translation self-checks; no learning or production edits. Temporal kernel/ramp anomaly recorded, not claimed sole heading cause.'))
    print('OUTPUT',out,flush=True)


if __name__=='__main__':main()
