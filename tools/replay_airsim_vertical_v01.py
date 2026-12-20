"""Frozen AirSim replay. Four decimation phases keep each patch centered."""
from airsim_depth_common_v01 import ROOT,DT,CASES,np,sha,load,dump,register,stamp,Path
from mstd.v1 import MotionEnergyV1
from run_neural_relative_yaw_spatial_v01 import verify_freeze
import cv2

BASE=ROOT/'experiments/validation'
PRE=BASE/'20261219_133731_699784__airsim_pi3_prepare_640x192_f000600__image_cpu__r01'
REF=BASE/'20261219_140826_238193__airsim_depth_compare_160x48_f000600__py_rate_cpu__r01'
GEO=BASE/'20261219_141728_900259__airsim_ideal_160x48_f000480__numpy_cpu__r01'

def checked(p):
    if sha(p)!=load(p.parent/'checksums.json')[p.name]:
        raise ValueError(p)
    return p

def main():
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(freeze)
    inputs=[checked(PRE/'reference_and_gray.npz'),checked(REF/'local_v1_rates.npz'),Path(__file__),ROOT/'src/mstd/v1.py']
    data=np.load(inputs[0])
    gray=data['gray']
    xy=data['positions']
    old=np.load(inputs[1])
    np.testing.assert_array_equal(old['positions'],xy)
    rates=old['rates'].reshape(480,32,9,28)
    center=xy[:,4]
    offsets=xy-center[:,None]
    signed=np.empty_like(rates)
    half=np.empty_like(rates)
    diff=np.zeros(3)
    out=BASE/(stamp()+'__airsim_vertical_replay_160x48_f000600__py_rate_cpu__r01')
    out.mkdir()
    print(out,flush=True)
    for ci,seq in enumerate(gray):
        full=MotionEnergyV1(160,48,DT)
        phases=[(a,b,MotionEnergyV1(80,24,DT),np.where((center[:,0]%2==a)&(center[:,1]%2==b))[0]) for a in (0,1) for b in (0,1)]
        for p,image in enumerate(seq):
            r=full.step(image,p*DT,return_stages=True)
            i=ci*80+p-20
            if p>=20:
                np.testing.assert_array_equal(r['rates'][0][:,xy[:,:,1],xy[:,:,0]].transpose(1,2,0),rates[i])
                signed[i]=r['linear'][0][:,xy[:,:,1],xy[:,:,0]].transpose(1,2,0)
                for j in range(3):
                    z=r['rates'][j][:,xy[:,:,1],xy[:,:,0]].transpose(1,2,0).astype(float)
                    norm=lambda x:x/np.maximum(x.sum(-1,keepdims=True),1e-30)
                    diff[j]=max(diff[j],abs(norm(z)-norm(rates[i].astype(float))).max())
            blur=cv2.GaussianBlur(image,(7,7),1.)
            for a,b,m,ids in phases:
                h=m.step(blur[b::2,a::2].copy(),p*DT)
                if p>=20:
                    coords=center[ids,None]//2+offsets[ids]
                    assert (coords>=0).all() and (coords<[80,24]).all()
                    half[i,ids]=h[0][:,coords[:,:,1],coords[:,:,0]].transpose(1,2,0)
        print(CASES[ci],diff,flush=True)
    verify_freeze(freeze)
    np.savez_compressed(out/'patches.npz',linear=signed,half_rates=half,xy=xy,source_frames=np.arange(20,100))
    dump(out/'metadata.json',dict(dt_s=DT,cases=CASES,layout='case-major frame, location, patch, channel',
        normalized_channel_max_difference=diff.tolist(),half='7x7 Gaussian sigma 1, stride 2 matched parity, no change to V1',provenance=full.provenance()))
    register(out,'validation',[PRE.name,REF.name],{p.relative_to(ROOT).as_posix():sha(p) for p in inputs},'Offline frozen V1 stage replay and aligned half resolution. Half rates in Hz.')

if __name__=='__main__':
    main()
