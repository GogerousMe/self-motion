"""GT-only directional coverage screening for local KITTI and TUM archives."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import zipfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mstd.egomotion_truth import camera_motion_reference, quaternion_xyzw_rotations
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json

CENTERS=np.arange(-20,21,5)
PROFILES={'low_rotation':(1.,3.),'moderate_rotation':(5.,10.),'rotation_challenge':(30.,60.)}
DEVELOPMENT_KITTI={'00','01','02','04','08'}


def angle_bins(angles):
    angles=np.asarray(angles)
    bins=np.searchsorted(np.arange(-17.5,18,5),angles,side='right').astype(int)
    return np.where(np.isfinite(angles)&(np.abs(angles)<=20),bins,-1)


def interval_overlap(a,b):
    return a['support_start_time_s']<=b['support_end_time_s'] and b['support_start_time_s']<=a['support_end_time_s']


def select_disjoint(rows,limit):
    """Prevent overlap across bins/profiles using complete image and GT support."""
    ordered=sorted(rows,key=lambda r:(list(PROFILES).index(r['rotation_profile']),
                   -r['nominal_evaluation_s'],r['rotation_step_p95_deg_s'],r['reference_disagreement_p95_deg'],r['start_frame']))
    selected=[]
    counts=Counter()
    for row in ordered:
        key=(row['rotation_profile'],row['direction_center_deg'],row['nominal_evaluation_s'])
        if counts[key]>=limit: continue
        if any(interval_overlap(row,old) for old in selected): continue
        selected.append(row);counts[key]+=1
    return selected


def interpolate_poses(poses,times):
    """Linear position plus shortest-arc SLERP, with ambiguous GT intervals flagged."""
    order=np.argsort(poses[:,0],kind='stable')
    sorted_poses=poses[order]
    unique,counts=np.unique(sorted_poses[:,0],return_counts=True)
    bad=unique[counts>1]
    clean=sorted_poses[~np.isin(sorted_poses[:,0],bad)]
    if len(clean)<2: raise ValueError('insufficient unique TUM ground truth')
    right=np.searchsorted(clean[:,0],times).clip(1,len(clean)-1)
    left=right-1
    width=clean[right,0]-clean[left,0]
    alpha=np.clip((times-clean[left,0])/width,0,1)
    positions=(1-alpha[:,None])*clean[left,1:4]+alpha[:,None]*clean[right,1:4]
    qa=clean[left,4:8];qb=clean[right,4:8]
    qa=qa/np.linalg.norm(qa,axis=1,keepdims=True)
    qb=qb/np.linalg.norm(qb,axis=1,keepdims=True)
    dot=(qa*qb).sum(axis=1)
    qb=np.where((dot<0)[:,None],-qb,qb)
    dot=np.clip(np.abs(dot),0,1)
    theta=np.arccos(dot)
    sine=np.maximum(np.sin(theta),1e-12)
    spherical=(np.sin((1-alpha)*theta)/sine)[:,None]*qa+(np.sin(alpha*theta)/sine)[:,None]*qb
    linear=(1-alpha[:,None])*qa+alpha[:,None]*qb
    quaternion=np.where((dot>.9995)[:,None],linear,spherical)
    rotations=quaternion_xyzw_rotations(quaternion)
    valid=(times>=clean[0,0])&(times<=clean[-1,0])&(width<=.05)
    for timestamp in bad: valid&=np.abs(times-timestamp)>.55
    return rotations,positions,valid,dict(duplicate_timestamp_count=len(bad),
        removed_ambiguous_pose_rows=int(np.sum(counts[counts>1])),
        reordered=not np.array_equal(order,np.arange(len(poses))),
        invalid_rgb_pose_associations=int((~valid).sum()),max_interpolation_gap_ms=50,
        method='linear position and shortest-arc quaternion SLERP; no extrapolated evaluation')


def screen_sequence(times,rotations,positions,valid,min_speed,durations=(2.,6.),warmup_s=2.):
    dt=float(np.median(np.diff(times)))
    half=max(1,int(round(.5/dt)))
    reference=camera_motion_reference(rotations,positions,times,half)
    short=camera_motion_reference(rotations,positions,times,1)
    n=len(times)
    full=(reference['reference_start_index']>0)&(reference['reference_end_index']<n-1)
    # A reference must not cross missing/interpolated-invalid camera poses.
    prefix=np.r_[0,np.cumsum(~valid)]
    valid=valid&full&(prefix[reference['reference_end_index']+1]-prefix[reference['reference_start_index']]==0)
    heading=reference['heading_x_deg'];bins=angle_bins(heading)
    difference=np.abs((heading-short['heading_x_deg']+180)%360-180)
    scope=(valid&(reference['speed_mps']>=min_speed)&(reference['velocity_camera_mps'][:,2]>0)
           &(np.abs(reference['bearing_y_deg'])<=5)&(bins>=0)&(difference<=2.5))
    warmup=int(np.ceil(warmup_s/dt))
    rows=[];counts=[]
    for duration in durations:
        evaluation=int(np.ceil(duration/dt))
        length=warmup+evaluation
        if n<length: continue
        starts=np.arange(n-length+1)
        bad_context=np.convolve((~valid).astype(int),np.ones(length,dtype=int),'valid')
        for band,center in enumerate(CENTERS):
            accepted_before=np.zeros(len(starts),bool)
            for profile,(window_limit,step_limit) in PROFILES.items():
                mask=scope&(bins==band)&(reference['rotation_window_deg_s']<=window_limit)&(reference['rotation_step_deg_s']<=step_limit)
                eligible=np.convolve(mask.astype(int),np.ones(evaluation,dtype=int),'valid')[warmup:warmup+len(starts)]
                qualifies=(eligible>=np.ceil(.95*evaluation))&(bad_context==0)
                exclusive=qualifies&~accepted_before
                accepted_before|=qualifies
                counts.append(dict(direction_center_deg=int(center),rotation_profile=profile,nominal_evaluation_s=duration,
                                   overlapping_windows=int(exclusive.sum())))
                for start in starts[exclusive]:
                    first=int(start+warmup);end=int(start+length-1);sl=slice(first,end+1)
                    support_start=int(reference['reference_start_index'][start])
                    support_end=int(reference['reference_end_index'][end])
                    # Keep all candidates before disjoint selection, independent of model responses.
                    rows.append(dict(start_frame=int(start),evaluation_start_frame=first,end_frame_inclusive=end,
                        frames=length,warmup_frames=warmup,evaluation_frames=evaluation,
                        nominal_evaluation_s=duration,evaluation_duration_s=float(times[end]-times[first]+dt),
                        direction_center_deg=int(center),rotation_profile=profile,eligible_fraction=float(eligible[start]/evaluation),
                        start_time_s=float(times[start]),end_time_s=float(times[end]),
                        support_start_time_s=float(times[support_start]),support_end_time_s=float(times[support_end]),
                        heading_median_deg=float(np.median(heading[sl])),heading_min_deg=float(heading[sl].min()),
                        heading_max_deg=float(heading[sl].max()),heading_std_deg=float(heading[sl].std()),
                        rotation_step_p95_deg_s=float(np.percentile(reference['rotation_step_deg_s'][sl],95)),
                        rotation_window_p95_deg_s=float(np.percentile(reference['rotation_window_deg_s'][sl],95)),
                        speed_mean_mps=float(reference['speed_mps'][sl].mean()),
                        vertical_bearing_p95_abs_deg=float(np.percentile(np.abs(reference['bearing_y_deg'][sl]),95)),
                        reference_disagreement_p95_deg=float(np.percentile(difference[sl],95)),
                        source_median_frame_ms=dt*1000))
    low=scope&(reference['rotation_window_deg_s']<=1)&(reference['rotation_step_deg_s']<=3)
    summary=dict(frames=n,duration_s=float(times[-1]-times[0]),median_frame_ms=dt*1000,
        valid_reference_frames=int(valid.sum()),in_scope_stable_reference_frames=int(scope.sum()),
        low_rotation_frames_by_direction={str(int(c)):int(np.sum(low&(bins==i))) for i,c in enumerate(CENTERS)},
        moving_in_scope_frames_by_direction={str(int(c)):int(np.sum(scope&(bins==i))) for i,c in enumerate(CENTERS)},
        direction_unstable_reference_frames=int(np.sum(valid&(difference>2.5))),
        stationary_candidate_frames=int(np.sum(valid&(short['speed_mps']<min_speed/10))),
        rotation_dominant_candidate_frames=int(np.sum(valid&(short['speed_mps']<min_speed)&(short['rotation_window_deg_s']>5))),
        scope_out_vertical_frames=int(np.sum(valid&(np.abs(reference['bearing_y_deg'])>5))),
        scope_out_reverse_frames=int(np.sum(valid&(reference['velocity_camera_mps'][:,2]<=0))),
        scope_out_horizontal_frames=int(np.sum(valid&(bins<0))),
        window_counts=counts)
    return summary,rows,reference


def read_archive(path):
    """Read metadata and inventory only. Source archives remain untouched."""
    metadata={};members=set()
    if path.suffix=='.zip':
        with zipfile.ZipFile(path) as source:
            members=set(source.namelist())
            for name in members:
                if name.endswith('/groundtruth.txt') or name.endswith('/rgb.txt'):
                    metadata[name]=source.read(name)
    else:
        with tarfile.open(path,'r|gz') as source:
            for item in source:
                members.add(item.name)
                if item.isfile() and (item.name.endswith('/groundtruth.txt') or item.name.endswith('/rgb.txt')):
                    metadata[item.name]=source.extractfile(item).read()
    ground=next(name for name in metadata if name.endswith('/groundtruth.txt'))
    rgb=next(name for name in metadata if name.endswith('/rgb.txt'))
    poses=np.loadtxt(io.BytesIO(metadata[ground]))
    entries=[line.split() for line in metadata[rgb].decode('utf-8-sig').splitlines() if line.strip() and not line.lstrip().startswith('#')]
    times=np.array([float(row[0]) for row in entries])
    prefix=rgb.rpartition('/')[0]+'/'
    names=[prefix+row[1] for row in entries]
    present=np.array([name in members for name in names])
    return poses,times,present,dict(groundtruth_member=ground,rgb_member=rgb,
        source_metadata_sha256={name:hashlib.sha256(data).hexdigest() for name,data in metadata.items()},
        missing_rgb_files=int((~present).sum())),names


def write_csv(path,rows):
    import csv
    if not rows:
        path.write_text('',encoding='utf-8');return
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with path.open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kitti',type=Path,default=Path(r'E:\SLAM数据\KITTI'))
    parser.add_argument('--tum',type=Path,default=Path(r'E:\SLAM数据\TUM\RGBD'))
    parser.add_argument('--include-tgz',action='store_true')
    parser.add_argument('--limit-per-group',type=int,default=3)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.limit_per_group<1: parser.error('positive group limit required')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    output=args.output or ROOT/'experiments/validation'/f'{stamp}__real_heading_coverage__gt_screen_cpu__r01'
    output=output.resolve()
    if not output.is_relative_to(ROOT/'experiments/validation'): parser.error('output must be under experiments/validation')
    output.mkdir(parents=True,exist_ok=False)
    artifact=dict(schema='mstd-artifact-v1',id=output.name,kind='validation',status='running',stimulus_ids=[],parent_run_ids=[],
                  input_paths=[str(args.kitti),str(args.tum)],notes='GT-only camera translation direction coverage; no model fitting or accuracy acceptance.')
    summaries=[];selected=[];candidates=[];failures=[]
    try:
        for sequence in range(11):
            name=f'{sequence:02d}';folder=args.kitti/'data_odometry_gray/dataset/sequences'/name
            pose_path=args.kitti/'KITTI_POSE/dataset/poses'/(name+'.txt');times_path=folder/'times.txt'
            poses=np.loadtxt(pose_path).reshape(-1,3,4);times=np.loadtxt(times_path)
            names={p.name for p in (folder/'image_0').glob('*.png')}
            if len(poses)!=len(times): raise ValueError(f'KITTI {name} pose/time count mismatch')
            present=np.array([f'{i:06d}.png' in names for i in range(len(times))])
            summary,rows,reference=screen_sequence(times,poses[:,:,:3],poses[:,:,3],present,1.)
            split='development' if name in DEVELOPMENT_KITTI else 'heldout'
            for row in rows: row.update(dataset='kitti',sequence=name,split=split,image_directory=str(folder/'image_0'))
            chosen=select_disjoint(rows,args.limit_per_group)
            summary.update(dataset='kitti',sequence=name,split=split,
                           source_hashes={str(p):file_sha256(p) for p in (pose_path,times_path,folder/'calib.txt')})
            summaries.append(summary);selected.extend(chosen);candidates.extend(rows)
            table=np.stack((times,reference['heading_x_deg'],reference['speed_mps'],reference['rotation_step_deg_s'],reference['rotation_window_deg_s']),axis=1)
            dump_json(output/f'kitti{name}_reference.json',dict(columns=['timestamp','heading_deg','speed_mps','rotation_step_deg_s','rotation_window_deg_s'],values=table.tolist()))
            print('KITTI',name,'candidate windows',len(rows),'disjoint selected',len(chosen),flush=True)
        archives=sorted(args.tum.glob('*.zip'))
        skipped=sorted(args.tum.glob('*.tgz'))
        if args.include_tgz: archives+=skipped;skipped=[]
        for path in archives:
            print('TUM reading',path.name,flush=True)
            try:
                poses,times,present,metadata,names=read_archive(path)
                rotations,positions,valid,association=interpolate_poses(poses,times)
                summary,rows,reference=screen_sequence(times,rotations,positions,valid&present,.02)
                name=path.name.removeprefix('rgbd_dataset_').removesuffix('.zip').removesuffix('.tgz')
                # Dataset-level split fixed from its identifier before any model output is examined.
                split='development' if int(hashlib.sha256(name.encode()).hexdigest()[:8],16)%2==0 else 'heldout'
                for row in rows:
                    row.update(dataset='tum',sequence=name,split=split,archive=str(path),
                               first_rgb_member=names[row['start_frame']],last_rgb_member=names[row['end_frame_inclusive']])
                chosen=select_disjoint(rows,args.limit_per_group)
                summary.update(dataset='tum',sequence=name,split=split,archive=str(path),association=association,**metadata)
                summaries.append(summary);selected.extend(chosen);candidates.extend(rows)
                print('TUM',name,'candidate windows',len(rows),'disjoint selected',len(chosen),flush=True)
            except (ValueError,KeyError,StopIteration) as error:
                failures.append(dict(archive=str(path),error=str(error)))
                print('TUM metadata excluded',path.name,str(error),flush=True)
        coverage=[]
        for dataset in ('kitti','tum'):
            for profile in PROFILES:
                for center in CENTERS:
                    pool=[row for row in candidates if row['dataset']==dataset and row['rotation_profile']==profile and row['direction_center_deg']==center]
                    chosen=[row for row in selected if row['dataset']==dataset and row['rotation_profile']==profile and row['direction_center_deg']==center]
                    coverage.append(dict(dataset=dataset,rotation_profile=profile,direction_center_deg=int(center),
                        overlapping_candidate_windows=len(pool),selected_disjoint_clips=len(chosen),
                        selected_development=sum(row['split']=='development' for row in chosen),
                        selected_heldout=sum(row['split']=='heldout' for row in chosen),
                        source_sequences=len({row['sequence'] for row in chosen})))
        result=dict(schema='mstd-heading-coverage-v1',criteria=dict(centers_deg=CENTERS.tolist(),
            bin_edges_deg=[-20,-17.5,-12.5,-7.5,-2.5,2.5,7.5,12.5,17.5,20],
            warmup_s=2,evaluation_s=[2,6],min_eligible_fraction=.95,max_vertical_deg=5,
            max_reference_disagreement_deg=2.5,kitti_min_speed_mps=1,tum_min_speed_mps=.02,
            rotation_profiles={key:dict(window_max_deg_s=value[0],step_max_deg_s=value[1]) for key,value in PROFILES.items()},
            reference='centered ~1s camera-frame translation, compared to short reference; exact native times',
            independence='no overlap of full input and GT support within each source sequence'),
            sequences=summaries,coverage=coverage,selected=selected,
            archive_failures=failures,unscanned_archives=[str(p) for p in skipped],
            note='Overlapping windows are not independent trials. Selected counts depend on length preference and a per-sequence/group cap.')
        dump_json(output/'inventory.json',result)
        write_csv(output/'coverage.csv',coverage);write_csv(output/'selected_clips.csv',selected)
        write_csv(output/'candidate_windows.csv',candidates)
        artifact.update(status='completed',source_hashes={str(Path(__file__).relative_to(ROOT)):file_sha256(Path(__file__)),
                         'src/mstd/egomotion_truth.py':file_sha256(ROOT/'src/mstd/egomotion_truth.py')})
    except BaseException:
        artifact['status']='failed';raise
    finally:
        from run_mt_spatial_controls import register_run
        register_run(output,artifact)
    print('OUTPUT',output.relative_to(ROOT).as_posix(),flush=True)


if __name__=='__main__':main()
