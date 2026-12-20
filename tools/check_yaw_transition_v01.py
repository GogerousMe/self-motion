"""Matched temporal transition audit on frozen V1."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys
import struct
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'cache/time_acceptance_python_deps'), str(ROOT/'src'), str(ROOT/'tools/prototypes'), str(ROOT/'tools')]
import numpy as np
import cv2
from neural_relative_yaw_spatial_v01 import digest
from neural_yaw_reliability_filter_audit_v01 import SAMPLE_XY
from neural_yaw_texture_check_v01 import W, H, FX, append_registry
from run_neural_relative_yaw_spatial_v01 import load, dump, verify_freeze
from mstd.v1 import MotionEnergyV1
from mstd.calibration import STIM_SIGNATURE, inspect_stimulus
from validate_neural_yaw_analytic_unseen_v01 import atlas, world_points
from check_yaw_soft_depth_v01 import depth_blocks, local_measurement, quality_weights, RateConstraints
from audit_yaw_false_positions_v01 import ideal
from yaw_separation_v01 import separate, X, C

DT, N, EVENT = .104, 48, 28
PARENT = '20261218_131556__yaw_separation_160x48_f000288__numpy_cpu__r01'
PAIRS = {'positive':(1,1),'negative':(-1,-1),'still':(0,0),'start':(0,1),'stop':(1,0),'reverse':(1,-1)}
REFERENCE = {1:'positive',-1:'negative',0:'still'}


def specifications():
    specs = []
    t = np.arange(N)-EVENT
    for i,family in enumerate(('difference_noise','crossed_grid')):
        for j,layout in enumerate(('plane4p5','stripes4_10')):
            group = family+'_'+layout
            for mode,(before,after) in PAIRS.items():
                angles = t*DT*1.25*np.where(t<0,before,after)
                specs.append(dict(name=group+'_'+mode,group=group,family=family,layout=layout,
                    seed=181210+i*10+j,mode=mode,angles_deg=angles.tolist(),tx=0.,loss_frames=None))
    return specs


def main():
    specs = specifications()
    solver = RateConstraints()
    freeze = load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']; verify_freeze(freeze)
    assert PARENT in (ROOT/'experiments/registry.csv').read_text(encoding='utf-8-sig')
    existing_inputs = (ROOT/'input/registry.csv').read_text(encoding='utf-8-sig')
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    rid = f'{stamp}__yaw_transition_160x48_f001152__py_rate_cpu__r01'
    sid = f'yaw_transition__160x48__f000048__dt104ms__v01__t{stamp}'
    assert sid not in existing_inputs
    out = ROOT/'experiments/validation'/rid; out.mkdir(exist_ok=False)
    bundle = ROOT/'input/stimuli/selfmotion'/sid; bundle.mkdir(exist_ok=False)
    sources = [Path(__file__),ROOT/'tools/validate_neural_yaw_analytic_unseen_v01.py',
               ROOT/'tools/check_yaw_soft_depth_v01.py',ROOT/'tools/audit_yaw_false_positions_v01.py',
               ROOT/'tools/run_neural_relative_yaw_spatial_v01.py',*sorted((ROOT/'tools/prototypes').glob('*.py'))]
    source_hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in sources}
    for p in sources:
        dest = out/'source_snapshot'/p.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dest)
    dump(out/'source_hashes.json', source_hashes)
    dump(out/'scene_manifest_before_generation.json', specs)
    plan = dict(id=rid, stimulus_id=sid, backend='py_rate_cpu', frame_interval_s=DT, frames_per_sequence=N,
        source_hashes=source_hashes,parent_run=PARENT,numpy=np.__version__,python=sys.version,
        scope='Matched pure yaw transitions. Synthetic reference depth. No training or deployment.',
        alignment='event image 28 at angle zero. Response p centered p-4. GT centered difference. First new interval ends 29.',
        local='unweighted median horizontal yaw proxy and mean absolute u,v errors px/frame',
        recovery='first 3 consecutive within .2 deg/s of target after center event, offsets >=1, null if absent',
        translation='mean length px/frame. compare matched constant control for same post-event trajectory')
    dump(out/'plan_before_generation.json', plan)
    artifact = dict(schema='mstd-artifact-v1', id=rid, kind='validation', status='running', stimulus_ids=[sid],
        parent_run_ids=[PARENT], input_paths=[bundle.relative_to(ROOT).as_posix()], input_sha256={}, notes=plan['scope'])
    dump(out/'artifact.json', artifact)
    append_registry(ROOT/'experiments/registry.csv', dict(id=rid, kind='validation', path=out.relative_to(ROOT).as_posix(),
        legacy_path='', status='running', parent_run_ids=PARENT, stimulus_ids=sid, notes=plan['scope']))
    print('OUTPUT', out.relative_to(ROOT).as_posix(), flush=True)
    yy, xx = np.indices((H, W)); pixels = np.stack([xx, yy], -1)
    rows, conditions, data_hashes = [], [], {}
    for index, spec in enumerate(specs):
        print('SEQUENCE', index+1, len(specs), spec['name'], flush=True)
        texture = atlas(spec['family'], spec['seed']); far = np.roll(texture, (181, 93), (0, 1))
        model = MotionEnergyV1(W, H, DT)
        folder = out/'sequences'/spec['name']; folder.mkdir(parents=True, exist_ok=False)
        path = bundle/(spec['name']+'.dat'); patches, seq, poses = [], [], []
        def visible(frame): return spec['loss_frames'] is None or not spec['loss_frames'][0] <= frame <= spec['loss_frames'][1]
        with path.open('xb') as stream:
            stream.write(struct.pack('<ifiBiii', STIM_SIGNATURE, 1., 5, 1, W, H, N))
            for frame in range(N):
                world = world_points(spec['layout'], spec['angles_deg'][frame], spec['tx']*frame*DT, pixels)
                mx = (world[..., 0]*50+1024).astype('f4'); my = (world[..., 1]*50+1024).astype('f4')
                assert mx.min()>1 and mx.max()<2046 and my.min()>1 and my.max()<2046
                image = np.where(world[..., 2] == 10, cv2.remap(far, mx, my, cv2.INTER_LINEAR),
                                 cv2.remap(texture, mx, my, cv2.INTER_LINEAR)).astype('uint8')
                if not visible(frame): image[:] = 127
                stream.write(image.tobytes()); raw = model.step(image, frame*DT)
                poses.append(dict(frame=frame, time_s=frame*DT, angle_deg=spec['angles_deg'][frame], position_x_m=spec['tx']*frame*DT, texture_available=visible(frame)))
                if frame < 20: continue
                patch = np.stack([raw[0, :, y, x] for x, y in SAMPLE_XY]).reshape(32, 9, 28)
                patches.append(patch)
                if frame<24: continue
                flow,mask,q,_,_ = local_measurement(patch,solver)
                weights = mask*quality_weights(q)
                inv = depth_blocks(spec,frame)
                locked = separate(flow,weights,np.ones(32),inv,True)[0]
                free,shift,mag = separate(flow,weights,np.ones(32),inv,False)
                truth = ideal(spec,frame)
                u,v = abs(flow-truth).mean(0)
                gt = (spec['angles_deg'][frame-3]-spec['angles_deg'][frame-5])/(2*DT)
                seq.append(dict(group=spec['group'],mode=spec['mode'],p=frame,offset=frame-4-EVENT,
                    gt=gt,u=float(u),v=float(v),local=float(np.median(-flow[:,0]/(C*(1+X*X)))),
                    locked=locked,free=free,translation=mag,shift=shift))
        assert inspect_stimulus(path)['frames'] == N
        h = digest(path); data_hashes[path.relative_to(ROOT).as_posix()] = h
        np.savez_compressed(folder/'local_v1_rates.npz', rates=np.asarray(patches, dtype='f4'), source_frames=np.arange(20, N), positions=np.asarray(SAMPLE_XY).reshape(32, 9, 2))
        data_hashes[(folder/'local_v1_rates.npz').relative_to(ROOT).as_posix()] = digest(folder/'local_v1_rates.npz')
        dump(folder/'recording_metadata.json', dict(schema='v1-sparse-patch-rates-v1', units='Hz', scale_index=0, layout='T_location_patch_filter',
            source_frames=list(range(20, N)), timestamps_s=[p*DT for p in range(20, N)], input_sha256=h, provenance=model.provenance()))
        dump(bundle/(spec['name']+'_poses.json'), poses); dump(folder/'predictions.json', seq)
        rows.extend(seq)
        conditions.append(dict(**spec, dat=path.name, sha256=h, poses=spec['name']+'_poses.json', response_path=folder.relative_to(ROOT).as_posix()))
        append_registry(ROOT/'input/registry.csv', dict(path=path.relative_to(ROOT).as_posix(), width=W, height=H, frames=N, channels=1, sha256=h, scope='reusable'))
        dump(bundle/'manifest.json', dict(status='running', plan=plan, conditions=conditions))
    index = {(r['group'],r['mode'],r['offset']):r for r in rows}
    assert len(index)==576
    summary = []
    for spec in specs:
        mode,group = spec['mode'],spec['group']
        before,after = PAIRS[mode]
        if before==after: continue
        ref = REFERENCE[after]
        def point(m,k):
            return index[group,m,k]
        for k in range(4,16):
            for key in ('local','locked','free','translation'):
                assert abs(point(mode,k)[key]-point(ref,k)[key])<1e-9
        target = 1.25*after
        def recovery(key):
            return next((k for k in range(1,14) if all(abs(point(mode,j)[key]-target)<=.2 for j in range(k,k+3))),None)
        summary.append(dict(group=group,mode=mode,recovery={k:recovery(k) for k in ('local','locked','free')}))
    dump(out/'summary.json',summary)
    dump(out/'predictions.json', rows); dump(out/'data_hashes.json', data_hashes)
    verify_freeze(freeze); assert all(digest(ROOT/p)==h for p,h in source_hashes.items()); assert all(digest(ROOT/p)==h for p,h in data_hashes.items())
    dump(bundle/'manifest.json', dict(status='completed', plan=plan, conditions=conditions))
    artifact.update(status='completed', input_sha256={p:h for p,h in data_hashes.items() if p.startswith('input/')}); dump(out/'artifact.json', artifact)
    dump(bundle/'artifact.json', dict(schema='mstd-artifact-v1', id=sid, kind='stimulus_bundle', status='completed', parent_run_ids=[PARENT],
        stimulus_ids=[sid], input_paths=[], input_sha256=digest(bundle/'manifest.json'), notes='New paired synthetic scene stimuli; all outputs and poses preserved.'))
    reg=ROOT/'experiments/registry.csv'; text=reg.read_bytes().decode('utf-8'); ls=text.splitlines(keepends=True)
    ix=[i for i,l in enumerate(ls) if l.startswith(rid+',')]; assert len(ix)==1; ls[ix[0]]=ls[ix[0]].replace(',running,', ',completed,',1); reg.write_bytes(''.join(ls).encode('utf-8'))
    dump(out/'checksums.json', {p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file()})
    print('COMPLETE',out.relative_to(ROOT).as_posix(), flush=True)


if __name__=='__main__':
    main()
