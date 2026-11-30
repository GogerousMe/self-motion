"""Export native PNG yaw controls to one320x96 suite; actual-pose truth offline."""
import argparse,csv,json,sys,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from prepare_airsim_heading_stimuli import load,dump,verify_checksums,write_dat,intrinsics_from_projection,resize_intrinsics,append_index,register_capture_sources
from collect_airsim_rotation import measured_truth
from collect_airsim_time_acceptance import target,interval_rate
from mstd.calibration import file_sha256

def main():
    p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--plan-only',action='store_true');args=p.parse_args()
    from time_interface_acceptance import verify_freeze,FREEZE
    verify_freeze()
    source=args.capture.resolve();source.relative_to((ROOT/'experiments/validation').resolve())
    if file_sha256(source/'frozen_time_interface.json')!=file_sha256(ROOT/FREEZE):raise ValueError('Capture freeze differs from current freeze')
    if not load(source/'completion.json')['complete'] or not load(source/'restore.json')['ok']:raise ValueError('Capture/restore incomplete')
    plan=load(source/'plan.json');summary=load(source/'summary.json')
    if plan['frame_ms']!=104 or plan['frames_per_condition']!=100 or summary['total_frames']!=1100 or summary['mode']!='rotation_time_acceptance_capture':raise ValueError('Wrong capture protocol')
    if file_sha256(ROOT/'configs/airsim/airsimnh_road090_time_acceptance_v01.json')!=plan['config_sha256']:raise ValueError('Holdout configuration mismatch')
    cases=summary['cases'];expected=[c['name'] for c in plan['config']['cases']]
    if len(expected)!=11 or [c['name'] for c in cases]!=expected:raise ValueError('Eleven time acceptance cases required in order')
    contract=plan['config']['frozen_contract']
    for group in ['neural_files','neural_source_sha256','observer_adapter_sha256','candidate_adapter_sha256']:
        if not all(file_sha256(ROOT/f)==h for f,h in contract[group].items()):raise ValueError('Frozen contract changed: '+group)
    k0=intrinsics_from_projection(load(source/'camera_info.json')['scene_projection_matrix'],640,192);k=resize_intrinsics(k0,(640,192),(320,96))
    bid='airsimnh_road090_time_acceptance__320x96__f000100__dt104ms__gray_resize__v01';bundle=ROOT/'input/stimuli/selfmotion'/bid
    if bundle.exists():raise FileExistsError('No overwrite: '+str(bundle))
    audit_info=dict(source_capture=source.relative_to(ROOT).as_posix(),target_bundle=bundle.relative_to(ROOT).as_posix(),intrinsics=k,conversion='Original PNG -> Pillow L -> LANCZOS320x96, no dropped/interpolated frames',model_run=False)
    if args.plan_only:print(json.dumps(audit_info,indent=2));return
    count=verify_checksums(source);parsed={};audits=[]
    for case in cases:
        folder=source/case['name'];assert load(folder/'completion.json')['complete']
        rows=[json.loads(s) for s in (folder/'frames.jsonl').read_text().splitlines() if s.strip()]
        assert len(rows)==100 and [r['index'] for r in rows]==list(range(100))
        recomputed=measured_truth(rows,104,case['speed_mps']==0);saved=load(folder/'heading_truth.json')['rows']
        assert len(saved)==100 and [t['frame'] for t in saved]==list(range(100))
        for i,(r,t) in enumerate(zip(recomputed,saved)):
            for key in ['alpha_x_deg','alpha_y_deg','nominal_speed_mps','nominal_yaw_rate_deg_s','rotation_step_deg']:
                assert (r[key] is None and t[key] is None) or (r[key] is not None and t[key] is not None and abs(r[key]-t[key])<1e-8)
            assert abs(r['nominal_yaw_rate_deg_s']-interval_rate(plan['config'],case,i,plan['base_route']))<.05
            assert abs(r['nominal_speed_mps']-case['speed_mps'])<.01
            if case['speed_mps']:
                assert abs(r['alpha_x_deg']-target(plan['config'],case,i,plan['base_route'])[2])<.05
            else:assert r['alpha_x_deg'] is None and r['displacement_m']<.001
        parsed[case['name']]=(rows,recomputed)
        audits.append(dict(case=case['name'],heading_first_last=[recomputed[0]['alpha_x_deg'],recomputed[-1]['alpha_x_deg']],yaw_rate_range=[min(t['nominal_yaw_rate_deg_s'] for t in recomputed),max(t['nominal_yaw_rate_deg_s'] for t in recomputed)]))
    # Moving optical centers must follow exactly the same sampled path for all yaw conditions.
    moving=[c['name'] for c in cases if c['speed_mps']>0]
    reference=np.array([r['scene_pose']['position_ned_m'] for r in parsed[moving[0]][0]])
    for name in moving:
        assert np.max(np.linalg.norm(np.array([r['scene_pose']['position_ned_m'] for r in parsed[name][0]])-reference,axis=1))<.001
    register_capture_sources(source,cases)
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f');audit=ROOT/'experiments/validation'/(stamp+'__airsim_time_acceptance_dat_preparation__image_cpu__r01');audit.mkdir(parents=True,exist_ok=False)
    artifact=dict(schema='mstd-artifact-v1',id=audit.name,kind='validation',status='running',parent_run_ids=[source.name],stimulus_ids=[],input_paths=[source.relative_to(ROOT).as_posix()],input_sha256=file_sha256(source/'checksums.json'),notes='Yaw PNG-to-DAT preparation, actual-pose truth recomputation; no model accuracy acceptance.')
    dump(audit/'artifact.json',artifact);dump(audit/'plan.json',audit_info);dump(audit/'completion.json',dict(complete=False));shutil.copy2(__file__,audit/'preparer_snapshot.py')
    bundle.mkdir(parents=True,exist_ok=False);(bundle/'preview').mkdir();conditions=[];tiles=[]
    try:
        dump(bundle/'intrinsics.json',k);dump(bundle/'calibration.json',dict(source_intrinsics=k0,target_intrinsics=k,scene_projection_matrix=load(source/'camera_info.json')['scene_projection_matrix'],pixel_center_map='u_new=(u_old+0.5)*scale-0.5',local_flow_GT_certified=False))
        for case in cases:
            name=case['name'];folder=source/name;rows,truth=parsed[name];sid=bid.replace('__320x96','_'+name+'__320x96');dat=bundle/(name+'.dat');info,hashes=write_dat(dat,folder,rows,(320,96))
            truth_file=name+'_truth.jsonl';map_file=name+'_frame_map.csv';source_file=name+'_source_frames.jsonl';(bundle/source_file).write_bytes((folder/'frames.jsonl').read_bytes());shutil.copy2(folder/'heading_truth.json',bundle/(name+'_native_heading_truth.json'))
            with (bundle/truth_file).open('x',encoding='utf-8') as f:
                for row,t in zip(rows,truth):
                    item=dict(t,expected_heading_deg=t['alpha_x_deg'],input_time_s=row['sequence_time_s'],source_scene_timestamp_raw=row['scene_timestamp_raw'],source_depth_timestamp_raw=row['depth_timestamp_raw'],phase=case['phase'])
                    f.write(json.dumps(item,allow_nan=False)+'\n')
            mapping=[dict(frame=i,source_file=(folder/r['scene_path']).relative_to(ROOT).as_posix(),source_sha256=file_sha256(folder/r['scene_path']),dat_frame_sha256=hashes[i],source_scene_timestamp_raw=r['scene_timestamp_raw'],source_depth_timestamp_raw=r['depth_timestamp_raw']) for i,r in enumerate(rows)]
            with (bundle/map_file).open('x',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,list(mapping[0]));w.writeheader();w.writerows(mapping)
            digest=file_sha256(dat);meta=dict(schema='airsim-rotation-stimulus-v1',stimulus_id=sid,stimulus=dat.name,stimulus_sha256=digest,**info,frame_ms=104,fps=1000/104,pixel_mode='gray',dtype='uint8',payload_layout='TYX',intrinsics_file='intrinsics.json',intrinsics_px=k,truth_file=truth_file,frame_map=map_file,source_frames_file=source_file,source_capture=folder.relative_to(ROOT).as_posix(),condition=case,conversion=audit_info['conversion'],timing='Assigned104ms, not raw exposure interval; original timestamps retained',evaluation=dict(warmup_frames=20,center_delay_frames=4,gt_offline_only=True),local_flow_GT_certified=False)
            dump(dat.with_suffix('.dat.json'),meta);conditions.append(dict(name=name,stimulus_id=sid,phase=case['phase'],speed_mps=case['speed_mps'],yaw_rate_deg_s=case.get('yaw_rate_deg_s'),yaw_profile=case['profile'],dat=dat.name,truth=truth_file,truth_sha256=file_sha256(bundle/truth_file),sha256=digest,**info))
            for i in [0,50,99]:
                with Image.open(folder/rows[i]['scene_path']) as image:tile=Image.new('RGB',(640,222));tile.paste(image.convert('L').resize((320,96),Image.Resampling.LANCZOS).resize((640,192)),(0,30))
                ImageDraw.Draw(tile).text((5,8),f'{name} frame{i} yaw profile:{case["profile"]}',fill=(0,255,0));tiles.append(tile)
            print('[DAT]',name,flush=True)
        sheet=Image.new('RGB',(1920,222*len(cases)))
        for i,tile in enumerate(tiles):sheet.paste(tile,((i%3)*640,(i//3)*222))
        sheet.save(bundle/'preview/inputs_contact_sheet.png')
        manifest=dict(schema='airsim-time-acceptance-stimulus-suite-v1',id=bid,source_capture=source.relative_to(ROOT).as_posix(),width=320,height=96,frame_ms=104,frames_per_condition=100,intrinsics=k,conditions=conditions,motion_config=plan['config'],frozen_contract=contract,evaluation=dict(warmup_frames=20,center_delay_frames=4,primary='candidate/formal vs p-4 GT; also report current p GT; transitions retained',transition_windows='motion_config per-case acceptance_events',pure_rotation='translation heading undefined; false publications only'),local_flow_GT_certified=False)
        dump(bundle/'manifest.json',manifest);dump(bundle/'artifact.json',dict(artifact,id=bid,kind='stimulus_bundle',status='completed',parent_run_ids=[source.name,audit.name],stimulus_ids=[c['stimulus_id'] for c in conditions]));dump(bundle/'verification.json',dict(native_roundtrip_all_frames=True,total_dat_frames=1100,files_sha256={p.relative_to(bundle).as_posix():file_sha256(p) for p in bundle.rglob('*') if p.is_file() and p.name!='verification.json'}))
        for c in conditions:append_index(ROOT/'input/registry.csv',dict(path=(bundle/c['dat']).relative_to(ROOT).as_posix(),width=320,height=96,frames=100,channels=1,sha256=c['sha256'],scope='reusable'),'path')
        append_index(ROOT/'experiments/registry.csv',dict(id=bid,kind='stimulus_bundle',path=bundle.relative_to(ROOT).as_posix(),status='completed',parent_run_ids=source.name+';'+audit.name,notes='Rotation suite; GT offline only;1100 native verified frames.'),'id')
        artifact['status']='completed';dump(audit/'summary.json',dict(source_files_verified=count,actual_pose_audit=audits,bundle=bundle.relative_to(ROOT).as_posix(),model_run=False));dump(audit/'completion.json',dict(complete=True,model_accuracy_passed=None))
    except BaseException:
        artifact['status']='failed';raise
    finally:
        dump(audit/'artifact.json',artifact);append_index(ROOT/'experiments/registry.csv',dict(id=audit.name,kind='validation',path=audit.relative_to(ROOT).as_posix(),status=artifact['status'],parent_run_ids=source.name,notes=artifact['notes']),'id')
    print('OUTPUT',bundle,'AUDIT',audit,flush=True)

if __name__=='__main__':main()
