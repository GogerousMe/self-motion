"""Matched-window localization and direction-only MSTd oracle, no fitting."""
import json,sys,random,shutil,importlib.util
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from check_learned_heading import load,GATE,model as make_mstd
from ground_texture_localization import image
from mstd.selfmotion import Camera,Motion,spawn
from mstd.reliability_scenes import samples
from mstd.v1 import MotionEnergyV1,ArrayOps
from mstd.readout_pooling import SpatialReadoutPool
from mstd.learned_readout import predict,eight_activity,UNITS
from mstd.multiscale_direction_candidate import head_from_v1
from mstd.motion_validity import scores
from mstd.reliability_replay import reduce_fields,replay
from mstd.mstd import DynamicsConfig
from mstd.validity import ValidityConfig
from mstd.readout import ReadoutConfig
from mstd.calibration import write_stimulus,file_sha256
from mstd.v1_recording import dump_json
from run_mt_spatial_controls import register_run,append_index

PARENT='experiments/validation/20261123_162208__ground_readout_nonlinear__py_rate_cpu__r01'
METHODS=['image_lk9','image_fb9','old_readout','diagnostic84']

def angular(v,gt):
    den=np.linalg.norm(v,axis=-1)*np.linalg.norm(gt,axis=-1)
    e=np.degrees(np.arccos(np.clip(np.sum(v*gt,axis=-1)/np.maximum(den,1e-12),-1,1)));return np.where(den>1e-12,e,180.)

def corner(im):
    f=im.astype(float);gy,gx=np.gradient(f);box=lambda a:cv2.boxFilter(a,-1,(5,5),normalize=True,borderType=cv2.BORDER_CONSTANT)
    xx,yy,xy=box(gx*gx),box(gy*gy),box(gx*gy);trace=xx+yy
    ratio=(trace-np.sqrt((xx-yy)**2+4*xy*xy))/2/np.maximum(trace,1e-12)
    contrast=np.sqrt(np.maximum(box(f*f)-box(f)**2,0));return ratio,contrast

def image_window(images):
    lk=[];fb=[];valid=[];box=lambda a:cv2.boxFilter(a,-1,(5,5),normalize=True,borderType=cv2.BORDER_CONSTANT)
    for previous,current in zip(images[:-1],images[1:]):
        a=previous.astype(float);b=current.astype(float);gy,gx=np.gradient((a+b)/2);it=b-a
        xx,yy,xy=box(gx*gx),box(gy*gy),box(gx*gy);bx,by=box(gx*it),box(gy*it);det=xx*yy-xy*xy
        u=-(yy*bx-xy*by)/np.maximum(det,1e-9);v=-(xx*by-xy*bx)/np.maximum(det,1e-9);lk.append(np.stack([u,v],axis=-1))
        backward=cv2.calcOpticalFlowFarneback(current,previous,None,.5,3,9,5,5,1.1,0)
        forward=cv2.calcOpticalFlowFarneback(previous,current,None,.5,3,9,5,5,1.1,0)
        y,x=np.indices(current.shape,dtype='f4');px=x+backward[:,:,0];py=y+backward[:,:,1]
        consistency=np.linalg.norm(backward+cv2.remap(forward,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT),axis=2)
        valid.append((consistency<=.75)&(px>=2)&(px<78)&(py>=2)&(py<78));fb.append(-backward)
    return np.median(lk,axis=0),np.median(fb,axis=0),np.mean(valid,axis=0)

def repeat_score(im,xy):
    if not len(xy):return np.zeros(0)
    dy,dx=np.mgrid[-2:3,-2:3];y=xy[:,1,None,None]+dy;x=xy[:,0,None,None]+dx
    f=im.astype(float);a=f[y,x].reshape(len(xy),-1);a-=a.mean(axis=1,keepdims=True);an=np.linalg.norm(a,axis=1)
    scores=[]
    for ox,oy in [(2,0),(-2,0),(4,0),(-4,0),(0,2),(0,-2),(0,4),(0,-4)]:
        b=f[y+oy,x+ox].reshape(len(xy),-1);b-=b.mean(axis=1,keepdims=True)
        scores.append(np.sum(a*b,axis=1)/np.maximum(an*np.linalg.norm(b,axis=1),1e-12))
    return np.max(scores,axis=0)

def main():
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');rid=f'{stamp}__matched_ground_localization__py_rate_cpu__r01'
    out=ROOT/'experiments/validation'/rid;out.mkdir(parents=True,exist_ok=False)
    sid=f'matched_ground_localization__80x80__f000040__dt50ms__v01__t{stamp}';inp=ROOT/'input/stimuli/selfmotion'/sid;inp.mkdir(parents=True,exist_ok=False)
    gate=load(ROOT/GATE);freeze=load(ROOT/PARENT/'freeze.json');model=load(ROOT/PARENT/'candidates.json')['nonlinear84']
    assert file_sha256(ROOT/PARENT/'candidates.json')==freeze['candidates_sha256']
    plan=dict(seeds=[14001,24001,29003],heading=0,speed_mps=3,frame_ms=50,scored_frames=[20,39],v1_center_delay=4,
        temporal_comparison='All methods use frames p-8..p. Image methods median8 adjacent flows on the same Eulerian grid; verify analytic ground flow is steady before doing so.',
        geometry_mask='Border6; plane validity erosion4; previous projection visible; no decoder/reference error based selection',
        texture_mask='center structure tensor min_eigen/trace>=.02 and contrast5x5>=5; report all geometry and texture-failed positions separately',
        decoder='Previously frozen nonlinear84, independent translation self-check before ground analysis',
        oracle='GT enters diagnostic oracle branch only, never actual/diagnostic decoder; exact same norms, gates, support and integration in each pair',
        no_training=True,displacement_edges=[.05,.125,.25,.5,.75,1,2,4],model_sha256=freeze['candidates_sha256'])
    dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py')
    op=ArrayOps();pool=SpatialReadoutPool(op,80,80,2);camera=Camera();v1=MotionEnergyV1(80,80,.05,'numpy','cpu')
    validation=[]
    for seed in [29001,29002]:
        rng=np.random.default_rng(seed);base=cv2.GaussianBlur(rng.integers(0,256,(120,120),dtype='u1'),(3,3),.6)[20:100,20:100]
        for speed in [.125,.25,.5,.75,1.,2.]:
            for angle in range(0,360,45):
                unit=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))]);images=[];v1.reset()
                for i in range(9):
                    shift=(i-4)*speed*unit;im=cv2.warpAffine(base,np.array([[1,0,shift[0]],[0,1,shift[1]]],dtype='f4'),(80,80),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                    images.append(im);raw=v1.step(im,i*.05)
                lk,fb,good=image_window(images);diag=head_from_v1(model,raw);ratio,contrast=corner(base)
                yy,xx=np.indices((80,80));keep=(xx>=6)&(xx<74)&(yy>=6)&(yy<74)&(ratio>=.02)&(contrast>=5)
                validation.append(dict(seed=seed,speed=speed,angle=angle,n=int(keep.sum()),
                    errors={k:float(angular(v,speed*unit)[keep].mean()) for k,v in [('image_lk9',lk),('image_fb9',fb),('diagnostic84',diag)]}))
        print('[self-check]',seed,flush=True)
    dump_json(out/'self_validation.json',validation)
    cfg=dict(intrinsics=camera.intrinsics,mstd_template_count=9,mstd_dynamics=vars(DynamicsConfig()),mstd_validity=vars(ValidityConfig(mode='geometry_support')),mstd_readout=vars(ReadoutConfig(mode='local_quadratic')))
    network=make_mstd(op,cfg,80,80);summary={};all_records=[];cases=[]
    branch_names=['actual_full','oracle_replace_surface','actual_surface','oracle_surface','actual_eligible','oracle_eligible','diagnostic_full']
    for seed in plan['seeds']:
        motion=Motion(speed_mps=3,heading_deg=0);rng=random.Random(seed);world=[spawn(camera,motion.pose(0),'ground',rng) for _ in range(600)]
        images=np.stack([image(camera,motion,world,'original',seed,i) for i in range(40)])
        dat=inp/f's{seed}.dat';write_stimulus(dat,80,80,(im.tobytes() for im in images));case=dict(seed=seed,stimulus=dat.name,sha256=file_sha256(dat));cases.append(case)
        dump_json(dat.with_suffix('.dat.json'),dict(**case,width=80,height=80,frames=40,frame_ms=50,intrinsics=camera.intrinsics,truth='Analytic persistent ground plane projection, samples function'))
        append_index(ROOT/'input/registry.csv',dict(path=dat.relative_to(ROOT).as_posix(),width=80,height=80,frames=40,channels=1,sha256=case['sha256'],scope='reusable'),['path','width','height','frames','channels','sha256','scope'])
        folder=out/f's{seed}';folder.mkdir();v1.reset();reduced=[];observations=[]
        for p in range(40):
            raw=v1.step(images[p],p*.05);x=pool(raw.sum(axis=0)).reshape(28,-1).T;head=predict(gate['direction_readout'],x)
            activity=eight_activity(head);activity/=1+activity.sum(axis=1,keepdims=True);actual=(activity@UNITS).reshape(80,80,2)
            mask=((scores(gate,x)>gate['threshold'])&(np.linalg.norm(head,axis=1)>1e-12)).reshape(80,80)
            diag=head_from_v1(model,raw);diag/=np.maximum(np.linalg.norm(diag,axis=2,keepdims=True),1e-12)
            actual=np.moveaxis(actual,-1,0)*mask[None];amplitude=np.linalg.norm(actual,axis=0)
            center=max(1,p-4);xy,flow,_=samples(camera,'ground',motion,center,50);xy=xy.astype(int)
            gt=np.zeros((80,80,2));valid=np.zeros((80,80),dtype='u1');gt[xy[:,1],xy[:,0]]=flow;valid[xy[:,1],xy[:,0]]=1
            distance=cv2.distanceTransform(valid,cv2.DIST_L2,3);yy,xx=np.indices((80,80))
            surface=(distance>=4)&(xx>=6)&(xx<74)&(yy>=6)&(yy<74)
            ratio,contrast=corner(images[max(0,p-4)]);texture=(ratio>=.02)&(contrast>=5);eligible=surface&texture
            unit=np.moveaxis(gt,-1,0).copy();unit/=np.maximum(np.linalg.norm(unit,axis=0)[None],1e-12)
            oracle=np.where(surface[None],unit*amplitude[None],actual) if p>=5 else actual.copy()
            fields=[actual,oracle,actual*surface[None],oracle*surface[None],actual*eligible[None],oracle*eligible[None],np.moveaxis(diag,-1,0)*amplitude[None]]
            supports=[actual,actual,actual*surface[None],actual*surface[None],actual*eligible[None],actual*eligible[None],actual]
            np.testing.assert_allclose(np.linalg.norm(oracle,axis=0),amplitude,atol=1e-12)
            reduced.append(reduce_fields(network,fields,supports))
            if p<20:continue
            # Verify steady ground flow at fixed image coordinates across the window.
            for t in [p-7,p]:
                tx,tv,_=samples(camera,'ground',motion,t,50)
                np.testing.assert_allclose(tv,flow,atol=1e-9);np.testing.assert_array_equal(tx,xy)
            lk,fb,refvalid=image_window(images[p-8:p+1]);positions=np.column_stack([xx[surface],yy[surface]])
            repetition=repeat_score(images[p-4],positions);target=gt[surface]
            old_full=np.moveaxis(actual,-1,0);original_ungated=(activity@UNITS).reshape(80,80,2)
            errors=np.stack([angular(v[surface],target) for v in [lk,fb,original_ungated,diag]],axis=1)
            obs=np.column_stack([np.full(len(positions),p),np.full(len(positions),p-4),positions,np.linalg.norm(target,axis=1),mask[surface],texture[surface],
                ratio[surface],contrast[surface],refvalid[surface],repetition,errors])
            observations.append(obs)
            if p==30:np.savez_compressed(folder/'frame30.npz',input=images[p-4],gt=gt,actual=np.moveaxis(actual,-1,0),diagnostic=diag,mask=mask,surface=surface,eligible=eligible,errors=errors,positions=positions)
        values=np.concatenate(observations);np.savez_compressed(folder/'local_samples.npz',values=values)
        rows=replay(network,reduced,.05)
        with (folder/'estimates.jsonl').open('x',encoding='utf-8') as f:
            for p,states in enumerate(rows):f.write(json.dumps(dict(frame=p,center_frame=p-4,input_time_s=p*.05,available_time_s=(p+1)*.05,branches=dict(zip(branch_names,states))))+'\n')
        stats={}
        for j,name in enumerate(branch_names):
            stable=[r[j] for r in rows[20:]];accepted=[r for r in stable if r['valid']]
            stats[name]=dict(candidate_mae_deg=float(np.mean([abs(r['candidate_deg']) for r in stable])),valid_frames=len(accepted),frames=20,
                formal_mae_deg=float(np.mean([abs(r['alpha_x_deg']) for r in accepted])) if accepted else None,
                rejections={reason:sum(reason in r['validity']['rejected_by'] for r in stable) for reason in ['evidence','active_fraction','template_score','geometry_excess']})
        summary[str(seed)]=stats;all_records.append(values);print('[ground]',seed,stats,flush=True)
    np.savez_compressed(out/'all_samples.npz',values=np.concatenate(all_records))
    dump_json(out/'sample_columns.json',['processed_frame','center_frame','x','y','displacement_px','gate_kept','texture_eligible','tensor_ratio','contrast','fb_valid_pair_fraction','repeat_score']+METHODS)
    dump_json(out/'mstd_summary.json',summary);dump_json(inp/'manifest.json',dict(cases=cases,plan=plan))
    for folder,kind in [(inp,'stimulus'),(out,'validation')]:register_run(folder,dict(schema='mstd-artifact-v1',id=folder.name,kind=kind,status='completed',parent_run_ids=[Path(PARENT).name],
        stimulus_ids=[sid],input_paths=[inp.relative_to(ROOT).as_posix()],input_sha256=file_sha256(inp/'manifest.json'),notes='Matched pixels/windows, fixed decoder validation, strict magnitude/support-preserving GT-direction diagnostic; no model fitting.'))
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
