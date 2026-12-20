"""Joint heading and yaw spatial diagnostic on frozen V1."""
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
from check_yaw_soft_depth_v01 import solve, local_measurement, quality_weights, RateConstraints
from yaw_population_joint_v02 import joint
from yaw_spatial_population_v01 import encode,predict

DT, N, CENTER = .104,32,24
PARENT = '20261218_141119__yaw_population_160x48_f001728__numpy_cpu__r01'


def specifications():
    specs = []
    for i,family in enumerate(('difference_noise','crossed_grid')):
        for j,layout in enumerate(('plane4p5','stripes4_10')):
            group = family+'_'+layout
            for a,tx in enumerate((-.085,0.,.085)):
                for b,rate in enumerate((-1.5,-.5,0.,.5,1.5)):
                    mode = ('mixed' if tx else 'yaw') if rate else ('translation' if tx else 'static')
                    angles = (np.arange(N)-CENTER)*DT*rate
                    specs.append(dict(name=f'{group}_t{a}_r{b}',group=group,family=family,layout=layout,
                        seed=181430+i*10+j,mode=mode,angles_deg=angles.tolist(),tx=tx,rate=rate,loss_frames=None))
    return specs


def main():
    specs = specifications()
    solver = RateConstraints()
    freeze = load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']; verify_freeze(freeze)
    assert PARENT in (ROOT/'experiments/registry.csv').read_text(encoding='utf-8-sig')
    existing_inputs = (ROOT/'input/registry.csv').read_text(encoding='utf-8-sig')
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    rid = f'{stamp}__yaw_joint_160x48_f001920__py_rate_cpu__r01'
    sid = f'yaw_joint__160x48__f000032__dt104ms__v01__t{stamp}'
    assert sid not in existing_inputs
    out = ROOT/'experiments/validation'/rid; out.mkdir(exist_ok=False)
    bundle = ROOT/'input/stimuli/selfmotion'/sid; bundle.mkdir(exist_ok=False)
    parent = out.parent/PARENT
    models = {}
    for family in ('crossed_grid','difference_noise'):
        file = parent/('heldout_'+family+'.npz')
        assert digest(file)==load(parent/'checksums.json')[file.name]
        with np.load(file) as f:
            models[family] = f['spatial']
    sources = [*sorted(parent.glob('heldout_*.npz')),Path(__file__),ROOT/'tools/validate_neural_yaw_analytic_unseen_v01.py',
               ROOT/'tools/check_yaw_soft_depth_v01.py',
               ROOT/'tools/run_neural_relative_yaw_spatial_v01.py',*sorted((ROOT/'tools/prototypes').glob('*.py'))]
    source_hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in sources}
    for p in sources:
        dest = out/'source_snapshot'/p.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dest)
    dump(out/'source_hashes.json', source_hashes)
    dump(out/'scene_manifest_before_generation.json', specs)
    plan = dict(id=rid, stimulus_id=sid, backend='py_rate_cpu', frame_interval_s=DT, frames_per_sequence=N,
        source_hashes=source_hashes,parent_run=PARENT,numpy=np.__version__,python=sys.version,
        scope='Paired lateral translation and yaw. Frozen first readout, joint fixed templates, old solver. No depth. No fitting.',
        alignment='center pose 24, scored response 24..31 refers to image 20..27. 4 groups x 3 shifts x 5 rates.',
        scoring='MAE yaw deg/s, false >=.3 at zero, translation sign threshold .5 for v1 and .08 px/frame joint. No rejection.')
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
                world = world_points(spec['layout'], spec['angles_deg'][frame], spec['tx']*(frame-CENTER)*DT, pixels)
                mx = (world[..., 0]*50+1024).astype('f4'); my = (world[..., 1]*50+1024).astype('f4')
                assert mx.min()>1 and mx.max()<2046 and my.min()>1 and my.max()<2046
                image = np.where(world[..., 2] == 10, cv2.remap(far, mx, my, cv2.INTER_LINEAR),
                                 cv2.remap(texture, mx, my, cv2.INTER_LINEAR)).astype('uint8')
                if not visible(frame): image[:] = 127
                stream.write(image.tobytes()); raw = model.step(image, frame*DT)
                poses.append(dict(frame=frame, time_s=frame*DT, angle_deg=spec['angles_deg'][frame], position_x_m=spec['tx']*(frame-CENTER)*DT, texture_available=visible(frame)))
                if frame < 20: continue
                patch = np.stack([raw[0, :, y, x] for x, y in SAMPLE_XY]).reshape(32, 9, 28)
                patches.append(patch)
                if frame<24: continue
                flow,mask,q,_,_ = local_measurement(patch,solver)
                weights = mask*quality_weights(q)
                yaw,lateral = joint(flow,weights)
                first,tx1 = predict(encode(flow,weights),models[spec['family']])
                seq.append(dict(seq=spec['name'],group=spec['group'],mode=spec['mode'],p=frame,
                    gt=spec['rate'],tx=spec['tx'],base=solve(flow,weights),first=float(first),joint=yaw,
                    tx_first=float(tx1),tx_joint=lateral))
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
    assert len(rows)==480
    summary = {}
    for mode in ('static','translation','yaw','mixed'):
        rr = [r for r in rows if r['mode']==mode]
        y = np.array([r['gt'] for r in rr])
        t = np.sign([r['tx'] for r in rr])
        summary[mode] = {}
        for key in ('base','first','joint'):
            a = np.array([r[key] for r in rr])
            d = dict(n=len(rr),mae=float(abs(a-y).mean()),p95=float(np.percentile(abs(a-y),95)),
                     false=int(((abs(a)>=.3)&(y==0)).sum()),sign_ok=int((a*y>0).sum()),
                     gain=float(a@y/(y@y)) if y@y>0 else None)
            if key!='base':
                score = np.array([r['tx_'+key] for r in rr])
                d['tx_ok'] = int(((np.sign(score)*(abs(score)>=(.5 if key=='first' else .08)))==t).sum())
            summary[mode][key]=d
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
