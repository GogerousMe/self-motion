"""Save sampled phase responses at the frozen long and short positions."""
from airsim_depth_common_v01 import ROOT,Path,np,sha,stamp,dump,register
from stage48_v01 import DATA,RUN,RESULT,CASES,ROWS
from score_cadence_v1_v01 import xy
from prototypes.v1_phase_4103 import sample,constraints,ANGLES,SIGMA,RADIUS,WAVELENGTH,TIME
from prototypes.dual_planar_v01 import windows
import zipfile,io,cv2

def main():
    archive = ROOT/'exports'/DATA/'results.zip'
    if sha(archive)!=RESULT:
        raise ValueError('4.7 archive hash')
    out = ROOT/'outputs/recordings/airsim'/(stamp()+'__road090_160x48_f002685__py_rate_cpu__r01')
    out.mkdir(parents=True)
    print(out,flush=True)
    frames = []
    with zipfile.ZipFile(archive) as z:
        for i,case in enumerate(CASES):
            with np.load(io.BytesIO(z.read(RUN+'/'+case+'_input.npz'))) as f:
                gray,t = f['gray'],f['times_ms']
            np.testing.assert_array_equal(t,np.arange(len(gray))*26)
            centers = np.arange(16,len(gray)-16)
            np.testing.assert_array_equal(centers,[n for c,n in ROWS if c==i])
            with np.load(io.BytesIO(z.read(RUN+'/'+case+'.npz'))) as f:
                np.testing.assert_array_equal(f['center_index'],centers)
            signals = dict(center_index=centers,times_ms=t)
            for name,step in [('long',4),('short',1)]:
                indices = centers[:,None]+step*np.arange(-4,5)
                np.testing.assert_array_equal(indices,[windows(case,t,int(t[c]))[name].indices for c in centers])
                r = sample(gray,xy,step)
                j,power,wrap = constraints(r,step,centers)
                signals[name+'_response'] = r.astype('complex64')
                signals[name+'_moments'] = j
                signals[name+'_power'] = power.astype('f4')
                signals[name+'_wrap'] = wrap.astype('f4')
                signals[name+'_indices'] = indices
            np.savez(out/(case+'.npz'),**signals)
            frames.extend(dict(sequence=case,frame=n,center_ms=int(ms),valid_center=int(16<=n<len(gray)-16))
                          for n,ms in enumerate(t))
            print(case,flush=True)
    from localize_4101 import write
    write(out,'frames.csv',frames)
    dump(out/'model_config.json',dict(cases=CASES,coordinates=xy.tolist(),angles=ANGLES.tolist(),seed=None,
        backend='numpy CPU',numpy=np.__version__,opencv=cv2.__version__,steps_ms=[104,26],center_step_ms=26,
        wavelength_px=WAVELENGTH,sigma_px=SIGMA,radius_px=RADIUS,temporal_weights=TIME.tolist(),
        coords='restored center, relative xy offsets on native grid',boundary='reflect, no edge duplication',
        response='frame,field,site,orientation,[Z,dZdx,dZdy]; real E, imaginary O; undimensioned',
        moments='center,field,site,[xx,xy,yy,xt,yt,tt], positive displacement target, native px/step',
        power='time weighted amplitude products, dimensionless',wrap='energy fraction with |phase|>0.9pi'))
    dump(out/'model_report.json',dict(input_frames=len(frames),centers=len(ROWS),fields=32,sites=9,
        precision='float64 analysis, complex64 recorded response, float64 recorded moments'))
    files = [archive,Path(__file__),ROOT/'tools/prototypes/v1_phase_4103.py',
             ROOT/'tools/prototypes/dual_planar_v01.py',ROOT/'tools/score_cadence_v1_v01.py',
             ROOT/'tools/stage48_v01.py',ROOT/'tools/prototypes/neural_yaw_reliability_filter_audit_v01.py']
    register(out,'recording',[RUN],{p.relative_to(ROOT).as_posix():sha(p) for p in files},
             'python -B tools/extract_phase_4103.py | quadrature responses for archived road090 inputs')
    print('registered',out.name)

if __name__=='__main__':
    main()
