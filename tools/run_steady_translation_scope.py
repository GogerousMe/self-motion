"""Frozen controlled scope audit. Actual inference completes before GT analysis."""
import argparse,sys,json,shutil
from copy import deepcopy
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.model import load_model_config
from mstd.simulation import simulate
from mstd.v1 import ArrayOps
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256,inspect_stimulus
from mstd.tensor_pipeline import TensorMSTd
from mstd.data import V1Spec
from mstd.mstd import DynamicsConfig
from mstd.readout import ReadoutConfig,heading_readout
from mstd.validity import ValidityConfig
from mstd.selfmotion import Motion
from mstd.reliability_scenes import camera_for,fixed_world,samples,plane_geometry
from mstd.localization import sample_field
from run_residual_entry_controls import load,read_rows,score
from run_mt_spatial_controls import register_run
from inspect_direction_reliability import relation

COLS=['frame','x','y','displacement_px_frame','mt_norm','confidence','gt_ux','gt_uy','pred_ux','pred_uy','error_deg','region']

def sampleable_points(xy,width,height):
    xy=np.asarray(xy)
    return (xy[:,0]>=0)&(xy[:,0]<=width-1)&(xy[:,1]>=0)&(xy[:,1]<=height-1)

def local_metrics(a):
    if not len(a):return dict(samples=0,coverage=None,direction_mae_deg=None,correct_and_emitted_fraction=None,horizontal_slope=None,horizontal_bias=None,left_sign_accuracy=None,right_sign_accuracy=None)
    keep=a[:,4]>=.02;em=a[keep];slope=None
    if len(em)>1 and np.var(em[:,6])>1e-8:slope=float(np.linalg.lstsq(np.column_stack([em[:,6],np.ones(len(em))]),em[:,8],rcond=None)[0][0])
    left=em[:,6]<-.2;right=em[:,6]>.2
    return dict(samples=len(a),emitted=int(keep.sum()),coverage=float(keep.mean()),direction_mae_deg=float(em[:,10].mean()) if len(em) else None,
        correct_and_emitted_fraction=float((keep&(a[:,10]<=22.5)).mean()),horizontal_slope=slope,
        horizontal_bias=float((em[:,8]-em[:,6]).mean()) if len(em) else None,
        left_sign_accuracy=float((em[left,8]<0).mean()) if left.any() else None,
        right_sign_accuracy=float((em[right,8]>0).mean()) if right.any() else None)

def acceptance(local,heading,ideal,criteria):
    cov=heading['valid_fraction']>=criteria['heading_coverage'];precision=(heading['candidate_mae_deg']<=ideal['candidate_mae_deg']+criteria['heading_gap_to_full_radial_diagnostic_deg'] and heading['formal_mae_deg'] is not None and ideal['formal_mae_deg'] is not None and heading['formal_mae_deg']<=ideal['formal_mae_deg']+criteria['heading_gap_to_full_radial_diagnostic_deg'])
    loc=(local['coverage'] is not None and local['coverage']>=criteria['local_coverage'] and local['direction_mae_deg'] is not None and local['direction_mae_deg']<=criteria['local_mae_deg'])
    return dict(local_screen=loc,heading_coverage=cov,heading_precision=precision,heading_screen=cov and precision,combined_screen=loc and cov and precision,not_real_world_certification=True)

def recorded(path,name):
    p=path/'monitors'/name;m=load(p/'metadata.json');assert m['complete'] and (p/'values.f32').stat().st_size==int(np.prod(m['shape']))*4
    return np.memmap(p/'values.f32',dtype='<f4',mode='r',shape=tuple(m['shape']))

def audit_case(folder,c,cfg,ops):
    """GT has no path into simulate; only analysis calls this function."""
    import cv2
    actual=read_rows(folder/'estimates.jsonl');camera=camera_for(c['width'],c['height']);world=fixed_world(camera,c['seed']);dt=c['frame_ms']/1000
    motion=Motion(mode='static') if c['static'] else Motion(speed_mps=c['speed_mps'],heading_deg=c['heading_deg'])
    field=recorded(folder,'mt_vectors');votes=recorded(folder,'heading_weighting_vectors');prob=recorded(folder,'heading_weighting_confidence')
    spec=V1Spec(c['width'],c['height'],tuple(-np.arange(8)*np.pi/4),**c['intrinsics']);centers=load(folder/'model_report.json')['model']['mstd_template_centers_px']
    make=lambda:TensorMSTd(ops,spec,centers,DynamicsConfig(**cfg['mstd_dynamics']),ValidityConfig(**cfg['mstd_validity']),ReadoutConfig(**cfg['mstd_readout']))
    native,ideal=make(),make();y,x=np.indices((c['height'],c['width']));heading=c['heading_deg'];radial=None
    if not c['static']:
        radial=np.stack([x-camera.cx-camera.fx*np.tan(np.deg2rad(heading)),y-camera.cy]);radial/=np.maximum(np.linalg.norm(radial,axis=0),1e-12)
    baserows=[];idealrows=[];local=[];outside=[];sampling_excluded=0
    for i,s in enumerate(actual):
        v=np.asarray(field[i]);weight=np.asarray(votes[i]);support=ops.array(v)
        idealv=weight if i<5 or c['static'] else radial*np.linalg.norm(weight,axis=0)[None]
        for net,value,rows in [(native,v,baserows),(ideal,idealv,idealrows)]:
            z=net.step(dict(vectors=ops.array(value),support_vectors=support,evidence=s['mt_evidence']),dt)
            candidate=heading_readout(z['activity'],net.centers,spec,z['winner_index'],True,net.readout_config)
            z.update(frame=i,candidate_alpha_x_deg=candidate['alpha_x_deg']);rows.append(z)
        if i<20 or c['static']:continue
        center=i-4;xy,flow,_=samples(camera,c['scene'],motion,center,c['frame_ms'],world)
        # Exclude unresolved point overlap using geometry only, for scoring only.
        if c['scene']=='cloud' and len(xy)>1:
            dist=np.sqrt(np.partition(np.sum((xy[:,None]-xy[None])**2,axis=-1),1,axis=1)[:,1]);keep=dist>=3;xy,flow=xy[keep],flow[keep]
        inside=sampleable_points(xy,camera.width,camera.height);sampling_excluded+=int((~inside).sum());xy,flow=xy[inside],flow[inside]
        disp=np.linalg.norm(flow,axis=1);keep=disp>1e-12;xy,flow,disp=xy[keep],flow[keep],disp[keep]
        pred=sample_field(np.moveaxis(v,0,-1),xy);p=sample_field(np.asarray(prob[i]),xy);norm=np.linalg.norm(pred,axis=1)
        gu=flow/np.maximum(disp[:,None],1e-12);pu=pred/np.maximum(norm[:,None],1e-12)
        err=np.degrees(np.arccos(np.clip(np.sum(gu*pu,axis=1),-1,1)));err[norm<1e-12]=180
        border=(xy[:,0]<6)|(xy[:,0]>=camera.width-6)|(xy[:,1]<6)|(xy[:,1]>=camera.height-6);region=np.where(border,0,2)
        if c['scene']!='cloud':
            rendered=plane_geometry(camera,c['scene'],motion.pose(center*dt))[3]
            distance=cv2.distanceTransform(rendered.astype('u1'),cv2.DIST_L2,3)
            nearest=np.rint(xy).astype(int);boundary=distance[nearest[:,1],nearest[:,0]]<=4;region[(~border)&boundary]=1
            defined=np.zeros_like(rendered);ixy=np.rint(xy).astype(int);defined[ixy[:,1],ixy[:,0]]=True
            mass=np.linalg.norm(weight,axis=0);outside.append(float(mass[~defined].sum()/max(float(mass.sum()),1e-12)))
        local.append(np.column_stack([np.full(len(xy),i),xy,disp,norm,p,gu,pu,err,region]))
    for branch,rows in [('native_vote',baserows),('ideal_radial_diagnostic',idealrows)]:
        with (folder/(branch+'.jsonl')).open('x',encoding='utf-8') as f:
            for row in rows:f.write(json.dumps(row,allow_nan=False)+'\n')
    a=np.concatenate(local) if local else np.zeros((0,len(COLS)));np.savez_compressed(folder/'local_samples.npz',values=a.astype('f4'))
    dump_json(folder/'local_sample_metadata.json',dict(columns=COLS,region_codes={'0':'image_border6px','1':'scene_internal_boundary4px','2':'other_defined'},GT_only_for_scoring=True,cloud='visible persistent points with geometric isolation>=3px; bilinear model samples',dense_outside_weight='mass outside analytic correspondence map is not automatically an error label'))
    expected=None if c['static'] else np.full(c['frames'],heading)
    stable={b:score(rows,expected,20,c['static']) for b,rows in [('integrated',actual),('native_vote',baserows),('ideal_radial_diagnostic',idealrows)]}
    all_frames={b:score(rows,expected,0,c['static']) for b,rows in [('integrated',actual),('native_vote',baserows),('ideal_radial_diagnostic',idealrows)]}
    full=local_metrics(a);interior=local_metrics(a[a[:,11]!=0]);regions={str(k):local_metrics(a[a[:,11]==k]) for k in range(3)}
    bydisp={}
    for lo,hi in [(0,.25),(.25,.5),(.5,1),(1,2),(2,4),(4,1e9)]:bydisp[f'{lo:g}_to_{hi:g}']=local_metrics(a[(a[:,3]>=lo)&(a[:,3]<hi)])
    emitted=a[:,4]>=.02;quality=relation(a[emitted,5],a[emitted,10]) if emitted.any() else None
    for v in [field,votes,prob]:v._mmap.close()
    return dict(case=c,stable=stable,all_frames=all_frames,local_full=full,local_interior=interior,local_regions=regions,local_displacement_bins=bydisp,
        reliability_vs_new_direction=quality,mean_vote_mass_outside_dense_truth=float(np.mean(outside)) if outside else None,bilinear_domain_excluded_points=sampling_excluded,
        oracle_scope='Full-support radial direction diagnostic: same actual vote amplitudes/support/time, corrects even GT-undefined background. Structural upper reference, not proof of image information or old GT-defined-only oracle.')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--suite',choices=['pilot','speed'],default='pilot');ap.add_argument('--backend',choices=['numpy','torch'],default='torch');ap.add_argument('--device',default='cuda');ap.add_argument('--record-v1',action='store_true');ap.add_argument('--plan-only',action='store_true');ap.add_argument('--reuse-actual',type=Path);ap.add_argument('--protocol',default='configs/steady_translation_scope_v01.json');ap.add_argument('--scenes',nargs='+',choices=['plane','ground','cloud']);args=ap.parse_args()
    protocol_path=ROOT/args.protocol;protocol=load(protocol_path);cases=protocol['cases']
    if args.suite=='pilot':cases=[c for c in cases if c['static'] or c['speed_mps']==3]
    if args.scenes:cases=[c for c in cases if c['scene'] in args.scenes]
    assert file_sha256(ROOT/protocol['manifest'])==protocol['manifest_sha256'] and file_sha256(ROOT/'src/mstd/reliability_scenes.py')==protocol['renderer_sha256']
    for c in cases:
        assert file_sha256(ROOT/c['stimulus'])==c['stimulus_sha256'] and file_sha256(ROOT/c['truth'])==c['truth_sha256'] and inspect_stimulus(ROOT/c['stimulus'])['frames']==40
    base=load_model_config(ROOT/protocol['model_config']);frozen={p:file_sha256(ROOT/p) for p in ['configs/readouts/constraint_residual_v01.json','configs/readouts/motion_gate_v01.json','configs/readouts/legacy_reliability_v01.json','src/mstd/v1.py','src/mstd/learned_mt.py','src/mstd/heading_weighting.py','src/mstd/tensor_pipeline.py']}
    reuse=None
    if args.reuse_actual:
        reuse=args.reuse_actual if args.reuse_actual.is_absolute() else ROOT/args.reuse_actual;reuse.relative_to(ROOT/'experiments/validation');old=load(reuse/'plan.json')
        assert old['frozen_files']==frozen and old['backend']==args.backend and old['device']==args.device and all(c in old['cases'] for c in cases)
    plan=dict(suite=args.suite,cases=cases,source_protocol=protocol_path.relative_to(ROOT).as_posix(),criteria=protocol['criteria'],criteria_role=protocol['criteria_role'],frozen_files=frozen,training=False,new_stimuli=False,backend=args.backend,device=args.device,warmup_frames=20,frame_ms=cases[0]['frame_ms'],record_v1=args.record_v1,independence=protocol['independence'],reserved=protocol['reserved_for_later'],reused_actual_source=reuse.relative_to(ROOT).as_posix() if reuse else None)
    if args.plan_only:print(json.dumps(plan,ensure_ascii=False,indent=2));return
    ops=ArrayOps(args.backend,args.device);stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19];token='cuda' if args.device.startswith('cuda') else 'cpu'
    out=ROOT/'experiments/validation'/f'{stamp}__steady_scope_{args.suite}_{cases[0]["width"]}x{cases[0]["height"]}_f{len(cases)*40:06d}__py_rate_{token}__r01';out.mkdir(parents=True,exist_ok=False);dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'runner_snapshot.py')
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=['20261124_112554_204__reliable_model_entry_mixed_f000520__py_rate_cuda__r01'],stimulus_ids=[Path(protocol['manifest']).parent.name],input_paths=[c['stimulus'] for c in cases],input_sha256=file_sha256(protocol_path),notes='Frozen integrated model scope screening on existing pure-translation plane/ground/cloud; GT analysis after actual inference; native-vote and full radial diagnostic; not new training or real-world acceptance.')
    summary=[]
    try:
        for j,c in enumerate(cases):
            cfg=deepcopy(base)
            for k in ['model','gate']:cfg['mt_direction_readout'][k+'_path']=str(ROOT/cfg['mt_direction_readout'][k+'_path'])
            cfg['heading_weighting']['model_path']=str(ROOT/cfg['heading_weighting']['model_path'])
            folder=out/c['name'];cfg.update(input=dict(kind='stimulus_dat',path=str(ROOT/c['stimulus'])),output=str(folder),backend=args.backend,device=args.device,frame_ms=c['frame_ms'],intrinsics=c['intrinsics'],progress_every=20)
            cfg['monitors']['v1']=args.record_v1
            print('[case]',j+1,'/',len(cases),c['scene'],c['heading_deg'],c['speed_mps'],flush=True)
            if reuse and (reuse/c['name']/'model_report.json').is_file():
                previous=load(reuse/c['name']/'model_report.json');assert previous['complete'] and previous['frames']==40 and previous['input']['stimulus_sha256']==c['stimulus_sha256']
                shutil.copytree(reuse/c['name'],folder);dump_json(folder/'reused_from.json',dict(source=(reuse/c['name']).relative_to(ROOT).as_posix(),original_preserved=True))
                if (folder/'scope_metrics.json').is_file():
                    summary.append(load(folder/'scope_metrics.json'));dump_json(out/'summary.json',summary);print('[reused completed]',c['name'],flush=True);continue
                cfg=load(folder/'model_config.json');print('[reused model]',c['name'],flush=True)
            else:simulate(cfg)
            item=audit_case(folder,c,cfg,ops)
            item['screen']=(dict(static_screen=item['all_frames']['integrated']['static_false_publications']==0) if c['static'] else acceptance(item['local_full'],item['stable']['integrated'],item['stable']['ideal_radial_diagnostic'],protocol['criteria']))
            dump_json(folder/'scope_metrics.json',item);summary.append(item);dump_json(out/'summary.json',summary)
            print('[screen]',c['name'],item['screen'],'heading',item['stable']['integrated']['candidate_mae_deg'],'local',item['local_full'],flush=True)
        assert all(file_sha256(ROOT/p)==h for p,h in frozen.items());artifact['status']='completed';dump_json(out/'completion.json',dict(complete=True,cases=len(cases),models_frozen=True,training=False))
    except BaseException:artifact['status']='failed';raise
    finally:register_run(out,artifact)
    print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)

if __name__=='__main__':main()
