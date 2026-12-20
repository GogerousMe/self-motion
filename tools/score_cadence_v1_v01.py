"""Frozen cadence and spatial comparison. No velocity labels for inference."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from airsim_depth_common_v01 import ROOT,np,sha,load,dump,register,stamp,fit,Path,DT
from run_airsim_depth_compare_v01 import local_measurement,quality_weights,RateConstraints,MotionEnergyV1,verify_freeze
from run_airsim_ideal_v01 import geometry
from neural_yaw_reliability_filter_audit_v01 import SAMPLE_XY
from concurrent.futures import ProcessPoolExecutor
import cv2,sys
from functools import lru_cache
xy=np.array(SAMPLE_XY).reshape(32,9,2)
centers=xy[:,4]

@lru_cache(None)
def model(w,dt):
    return MotionEnergyV1(w,w*3//10,dt)
def sample(images,coords,dt,verify):
    m=model(images.shape[2],dt)
    m.reset()
    m.history[1:]=np.float32(images[:8].astype(float)*.00392156863)
    result=m.step(images[8],0)[0][:,coords[:,:,1],coords[:,:,0]].transpose(1,2,0).copy()
    if verify:
        m.reset()
        for j,im in enumerate(images): full=m.step(im,j*dt)
        np.testing.assert_array_equal(result,full[0][:,coords[:,:,1],coords[:,:,0]].transpose(1,2,0))
    return result

@lru_cache(None)
def solver():return RateConstraints()
def run(inputs):
    index,frames,z,pos,rot,windows,k=inputs
    blurred=np.array([cv2.GaussianBlur(f,(7,7),1.) for f in frames])
    results=[]
    for ms,ids in windows.items():
        dt=int(ms)/1000
        raw=sample(frames[ids],xy,dt,index==0)
        half=np.empty_like(raw)
        for a in range(2):
            for b in range(2):
                select=(centers[:,0]%2==a)&(centers[:,1]%2==b)
                patch=xy[select]-centers[select,None]+centers[select,None]//2
                half[select]=sample(blurred[ids,b::2,a::2],patch,dt,index==0)
        f,mask,info,*_=local_measurement(raw,solver())
        w=mask*quality_weights(info)
        h,hm,hi,*_=local_measurement(half,solver())
        h*=2
        hw=hm*quality_weights(hi)
        v=np.column_stack((f[:,0],h[:,1]))
        triple=ids[3:6]
        ideal,_=geometry(centers,k,z,pos[triple],rot[triple])
        r=rot[triple[0]].T@rot[triple[2]]
        gt=np.rad2deg(np.arctan2(r[1,0],r[0,0]))/(2*dt)
        def yaw(x,q):
            y=fit(x,q,centers,k,1/z)
            return np.nan if y is None else y*DT/dt
        results.append(([gt,yaw(ideal,w),yaw(f,w),yaw(v,w),yaw(h,w),yaw(h,hw)],np.column_stack((ideal/dt,f/dt,h/dt,w,hw)),np.stack((raw,half))))
    return results

def main(p):
    frozen=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(frozen)
    assert all(sha(p/n)==h for n,h in load(p/'checksums.json').items())
    meta=load(p/'plan.json')
    f=np.load(p/'samples.npz')
    gray,pos,rot=f['gray'],f['pos'],f['rot']
    depth=f['depth'][:,centers[:,1],centers[:,0]].astype(float)
    assert np.isfinite(depth).all() and depth.min()>0
    tag=stamp()
    out=p.parent/(tag+'__cadence_v1_160x48_f000648__py_rate_cpu__r01')
    print(out,flush=True)
    with ProcessPoolExecutor(4) as pool:
        jobs=[(i,gray[i],depth[i],pos[i],rot[i],meta['windows'],meta['intrinsics']) for i in range(216)]
        res=list(pool.map(run,jobs,chunksize=3))
    y,local,rates=[np.array([[r[j] for r in block] for block in res]) for j in range(3)]
    targets=np.array([c['yaw'] for c in meta['cases']])
    print('max yaw deviation',abs(y[:,:,0]-targets[:,None]).max(),'missing',np.isnan(y).sum(),flush=True)
    np.testing.assert_allclose(y[:,:,0]-targets[:,None],0,atol=.01)
    verify_freeze(frozen)
    out.mkdir()
    np.savez_compressed(out/'records.npz',yaw=y,local=local,rates=rates,depth=depth,xy=xy)
    dump(out/'plan.json',dict(**meta,yaw_columns=['gt','ideal','original','vertical_half','both_half','half_native_weights'],
        local_columns=['ideal_u','ideal_v','original_u','original_v','half_u','half_v','quality','half_quality'],
        local_units='160x48 pixels/s',yaw_units='deg/s',rates='case,interval,scale,location,patch,28 channels Hz',
        intervals_ms=list(meta['windows']),half='Gaussian 7x7 sigma 1, parity aligned stride 2',robust='0.02 px/frame; AirSim depth; compare fixed original quality per interval and native half weights'))
    paths=[p/'samples.npz',p/'plan.json',Path(__file__),ROOT/'src/mstd/v1.py',ROOT/'tools/airsim_depth_common_v01.py',ROOT/'tools/run_airsim_ideal_v01.py']
    register(out,'validation',[p.name],{n.relative_to(ROOT).as_posix():sha(n) for n in paths},'Matched AirSim speed, cadence and spatial scale. Assigned times. Original and half scale rates.')
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
