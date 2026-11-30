"""Frozen ground texture localization; V1 stimulus-template probe, no weight fit."""
import sys,json,random,shutil,subprocess
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from check_learned_heading import load,GATE
from mstd.selfmotion import Camera,Motion,spawn,project,render
from mstd.reliability_scenes import plane_geometry,plane_image,samples
from mstd.v1 import MotionEnergyV1,ArrayOps
from mstd.readout_pooling import SpatialReadoutPool
from mstd.learned_readout import predict,eight_activity,UNITS
from mstd.localization import rate_activity
from mstd.calibration import write_stimulus,file_sha256
from mstd.v1_recording import dump_json
from run_mt_spatial_controls import register_run,append_index
import cv2

SEEDS=[14001,24001];KINDS=['original','balanced','ground_dots'];SPEEDS=[.125,.25,.5,1.,2.]

def angle_error(v,gt):
    den=np.linalg.norm(v,axis=-1)*np.linalg.norm(gt,axis=-1)
    return np.degrees(np.arccos(np.clip(np.sum(v*gt,axis=-1)/np.maximum(den,1e-12),-1,1)))

def image(camera,motion,world,kind,seed,i):
    pose=motion.pose(i*.05)
    if kind=='original':return plane_image(camera,'ground',pose,seed)
    if kind=='ground_dots':
        points=[project(camera,p,pose) for p in world]
        return np.frombuffer(render(camera,[p for p in points if p is not None]),dtype='u1').reshape(80,80)
    first,second,depth,valid=plane_geometry(camera,'ground',pose);ay,ax=np.gradient(first);by,bx=np.gradient(second)
    rng=np.random.default_rng(seed);value=np.full((80,80),127.5)
    for _ in range(12):
        frequency=rng.uniform(.035,.55);theta=rng.uniform(0,2*np.pi)
        fa,fb=4*frequency*np.cos(theta),.25*frequency*np.sin(theta);phase=rng.uniform(0,2*np.pi)
        gx,gy=2*np.pi*(fa*ax+fb*bx),2*np.pi*(fa*ay+fb*by)
        value+=15*np.exp(-.5*.4**2*(gx*gx+gy*gy))*np.sin(2*np.pi*(fa*first+fb*second)+phase)
    return np.clip(np.floor(np.where(valid,value,16)+.5),0,255).astype('u1')

def decode(x,gate):
    head=predict(gate['direction_readout'],x);a=eight_activity(head);a/=1+a.sum(axis=-1,keepdims=True)
    return a@UNITS

def main():
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    sid=f'ground_texture_localization__80x80__f000040__dt50ms__v01__t{stamp}';inp=ROOT/'input/stimuli/selfmotion'/sid;inp.mkdir(parents=True,exist_ok=False)
    out=ROOT/'experiments/validation'/f'{stamp}__ground_texture_localization__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    gate=load(ROOT/GATE);gate_sha=file_sha256(ROOT/GATE);camera=Camera();motion=Motion(speed_mps=3,heading_deg=0);ops=ArrayOps();pool=SpatialReadoutPool(ops,80,80,2)
    plan=dict(seeds=SEEDS,kinds=KINDS,heading_deg=0,speed_mps=3,frames=40,frame_ms=50,processed_frame=30,center_frame=26,
        training=False,frozen_gate_sha256=gate_sha,bank_angles=list(range(0,360,45)),bank_speeds=SPEEDS,
        probe='Same observed center image uniformly shifted for nine frames. Match normalized V1 profiles at identical pixels; no weight optimization.',
        probe_limits='A condition-specific information assay, not a deployable direction head; uniform shifts approximate local perspective motion only.',
        masks='Geometry: border6, center displacement.125..1px, |horizontal fraction|>=.5; corner: eigenvalue ratio>=.02 and patch contrast>=5 gray levels',
        dot_control='Ground point centers with constant retinal-size dots; this changes image scale/sparsity as well as texture, recorded explicitly.')
    dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');records={};cases=[]
    for seed in SEEDS:
        rng=random.Random(seed);world=[spawn(camera,motion.pose(0),'ground',rng) for _ in range(600)]
        xy,flow,_=samples(camera,'ground',motion,26,50);xy=xy.astype(int)
        keep=(xy[:,0]>=6)&(xy[:,0]<74)&(xy[:,1]>=6)&(xy[:,1]<69)&(xy[:,1]>44)
        norm=np.linalg.norm(flow,axis=1);keep&=(norm>=.125)&(norm<=1)&(abs(flow[:,0])/np.maximum(norm,1e-12)>=.5)
        xy=xy[keep];gt=flow[keep];ys,xs=xy[:,1],xy[:,0]
        for kind in KINDS:
            name=f's{seed}_{kind}';folder=out/name;folder.mkdir();images=np.stack([image(camera,motion,world,kind,seed,i) for i in range(40)])
            dat=inp/(name+'.dat');write_stimulus(dat,80,80,(im.tobytes() for im in images))
            c=dict(name=name,seed=seed,kind=kind,stimulus=dat.name,stimulus_sha256=file_sha256(dat),width=80,height=80,frames=40,frame_ms=50,intrinsics=camera.intrinsics)
            cases.append(c);dump_json(dat.with_suffix('.dat.json'),dict(schema='ground-texture-localization-v1',**c,geometry='identical ground plane and camera trajectory',truth='analytic reliability_scenes.samples'))
            append_index(ROOT/'input/registry.csv',dict(path=dat.relative_to(ROOT).as_posix(),width=80,height=80,frames=40,channels=1,sha256=c['stimulus_sha256'],scope='reusable'),['path','width','height','frames','channels','sha256','scope'])
            v1=MotionEnergyV1(80,80,.05,'numpy','cpu')
            for i in range(31):raw=v1.step(images[i],i*.05)
            np.save(folder/'v1_f030.npy',raw);features=pool(raw.sum(axis=0))[:,ys,xs].T
            pred=decode(features,gate);base=images[26]
            gx=cv2.Sobel(base.astype('f4'),cv2.CV_32F,1,0,ksize=3)/8;gy=cv2.Sobel(base.astype('f4'),cv2.CV_32F,0,1,ksize=3)/8
            xx=pool(gx*gx);yy=pool(gy*gy);cross=pool(gx*gy);trace=xx+yy
            eigmin=(trace-np.sqrt((xx-yy)**2+4*cross*cross))/2
            ratio=eigmin/np.maximum(trace,1e-12);contrast=np.sqrt(np.maximum(pool(base.astype(float)**2)-pool(base.astype(float))**2,0))
            corner=(ratio[ys,xs]>=.02)&(contrast[ys,xs]>=5)
            it=base.astype(float)-images[25].astype(float);bx=pool(gx*it);by=pool(gy*it);det=xx*yy-cross*cross
            u=-(yy*bx-cross*by)/np.maximum(det,1e-9);v=-(xx*by-cross*bx)/np.maximum(det,1e-9);lk=np.stack([u[ys,xs],v[ys,xs]],axis=1)
            bank=[];labels=[];bank_head=[]
            def stimulus_response(direction,speed):
                unit=np.array([np.cos(np.deg2rad(direction)),np.sin(np.deg2rad(direction))]);v1.reset()
                for t in range(9):
                    shift=(t-4)*speed*unit
                    shifted=cv2.warpAffine(base,np.array([[1,0,shift[0]],[0,1,shift[1]]],dtype='f4'),(80,80),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                    r=v1.step(shifted,t*.05)
                return pool(r.sum(axis=0))[:,ys,xs].T
            for speed in SPEEDS:
                for angle in range(0,360,45):
                    response=stimulus_response(angle,speed);bank.append(response);labels.append([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))]);bank_head.append(decode(response,gate))
            bank=np.stack(bank);labels=np.asarray(labels);normalized=bank/np.maximum(np.linalg.norm(bank,axis=2,keepdims=True),1e-12)
            def match(x):
                x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
                return labels[np.argmax(np.einsum('kpf,pf->kp',normalized,x),axis=0)]
            probe=match(features);control=[]
            for angle in range(0,360,45):
                response=stimulus_response(angle,.75);truth=np.tile([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))],(len(xy),1))
                control.append([float(angle_error(decode(response,gate),truth)[corner].mean()),float(angle_error(match(response),truth)[corner].mean())])
            contributions=features[:,:,None]*np.asarray(gate['direction_readout']['weights_28x2'])[None]
            cancellation=1-abs(contributions[:,:,0].sum(axis=1))/np.maximum(abs(contributions[:,:,0]).sum(axis=1),1e-12)
            np.savez_compressed(folder/'samples.npz',xy=xy,gt=gt,features=features,bank=bank,bank_labels=labels,prediction=pred,probe=probe,
                corner=corner,ratio=ratio[ys,xs],contrast=contrast[ys,xs],lk=lk,contributions=contributions,cancellation=cancellation)
            records[name]=dict(seed=seed,kind=kind,geometry_samples=len(xy),corner_samples=int(corner.sum()),corner_fraction=float(corner.mean()),
                input_gradient_x_share=float(np.sum(xx[ys,xs])/np.maximum(np.sum(trace[ys,xs]),1e-12)),
                frozen_head_mae=float(angle_error(pred,gt).mean()),frozen_head_corner_mae=float(angle_error(pred,gt)[corner].mean()) if corner.any() else None,
                lk_corner_mae=float(angle_error(lk,gt)[corner].mean()) if corner.any() else None,
                v1_probe_mae=float(angle_error(probe,gt).mean()),v1_probe_corner_mae=float(angle_error(probe,gt)[corner].mean()) if corner.any() else None,
                uniform_probe_control_head_mae=float(np.mean(np.array(control)[:,0])),uniform_probe_control_template_mae=float(np.mean(np.array(control)[:,1])),
                horizontal_cancellation=float(cancellation.mean()))
            dump_json(folder/'metrics.json',records[name]);print(name,records[name],flush=True)
    dump_json(inp/'manifest.json',dict(schema='ground-texture-localization-v1',cases=cases,protocol=plan));dump_json(out/'summary.json',records)
    assert file_sha256(ROOT/GATE)==gate_sha
    for folder,kind in [(inp,'stimulus'),(out,'validation')]:register_run(folder,dict(schema='mstd-artifact-v1',id=folder.name,kind=kind,status='completed',
        parent_run_ids=['20261119_183732_929__direction_reliability_study__py_rate_cpu__r01'],stimulus_ids=[sid],input_paths=[inp.relative_to(ROOT).as_posix()],
        input_sha256=file_sha256(inp/'manifest.json'),notes='Fixed ground motion; texture intervention and no-fit V1 template information assay. Default model unchanged.'))
    print('OUTPUT',out)

if __name__=='__main__':main()
