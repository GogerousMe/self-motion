"""Six matched road/yaw conditions, native PNG/depth/actual poses, no model."""
import argparse,csv,json,math,re,sys,subprocess,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import collect_airsim_heading as base

ROOT=base.ROOT
load=base.load
dump=base.dump
sha=base.sha

def register(folder,artifact):
    dump(folder/'artifact.json',artifact)
    index=ROOT/'experiments/registry.csv'
    with index.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;known={r['id'] for r in reader}
    if artifact['id'] in known:raise ValueError('Duplicate artifact identity')
    row=dict(id=artifact['id'],kind=artifact['kind'],path=folder.relative_to(ROOT).as_posix(),status=artifact['status'],parent_run_ids=';'.join(artifact['parent_run_ids']),stimulus_ids='',notes=artifact['notes'])
    with index.open('a',encoding='utf-8',newline='') as f:csv.DictWriter(f,fields).writerow({k:row.get(k,'') for k in fields})

def specs(config,route):
    initial=config['initial_translation_heading_deg']
    result=[dict(name='static',phase='static',speed_mps=0.,yaw_rate_deg_s=0.),
            dict(name='translation',phase='translation',speed_mps=route['speed_mps'],yaw_rate_deg_s=0.)]
    for phase,speed in [('rotation',0.),('translation_rotation',route['speed_mps'])]:
        for rate in config['yaw_rates_deg_s']:
            result.append(dict(name=phase+('_ym' if rate<0 else '_yp')+'001',phase=phase,speed_mps=speed,yaw_rate_deg_s=rate))
    return [dict(s,initial_heading_deg=initial) for s in result]

def target_at(spec,index,route):
    t=index*route['frame_ms']/1000
    return t,spec['speed_mps']*t,spec['initial_heading_deg']-spec['yaw_rate_deg_s']*t

def measured_truth(rows,frame_ms,no_translation):
    result=base.angular_truth(rows,frame_ms,no_translation)
    for i,r in enumerate(result):
        a=base.rotation(rows[r['source_lo']]['scene_pose']['orientation_xyzw'])
        b=base.rotation(rows[r['source_hi']]['scene_pose']['orientation_xyzw'])
        relative=a.T@b
        r['signed_yaw_step_deg']=math.degrees(math.atan2(relative[1,0],relative[0,0]))
        r['nominal_yaw_rate_deg_s']=r['signed_yaw_step_deg']/(frame_ms/1000)
    return result

def capture_cases(session,out,config):
    route=session.route;cases=[]
    for spec in specs(config,route):
        folder=out/spec['name'];folder.mkdir(exist_ok=False)
        artifact=dict(schema='mstd-artifact-v1',id=out.name+'__'+spec['name'],kind='validation',status='running',parent_run_ids=[out.name],stimulus_ids=[],input_paths=[out.relative_to(ROOT).as_posix()],input_sha256=sha(out/'plan.json'),notes='Actual-pose controlled yaw sequence; assigned cadence, no model, local flow GT uncertified.')
        dump(folder/'artifact.json',artifact);dump(folder/'completion.json',dict(complete=False))
        dump(folder/'plan.json',dict(parameters=dict(frame_ms=route['frame_ms'],heading_deg=spec['initial_heading_deg'],height=192,width=640),sequence_frames=route['frames'],warmup_frames=route['warmup_frames'],condition=spec,timing='assigned offline cadence; raw exposure times retained'))
        rows=[]
        try:
            for i in range(route['frames']):
                t,distance,heading=target_at(spec,i,route)
                session.place(distance,heading)
                row,_,_=session.capture(folder/'frames'/f'f{i:06d}',i,spec['phase'],distance,heading,t)
                no_translation=spec['speed_mps']==0
                row.update(heading_deg=None if no_translation else heading,rotation_command_deg_s=spec['yaw_rate_deg_s'],camera_yaw_target_deg=route['road_yaw_deg']-heading,translation_heading_defined=not no_translation)
                # metadata and frames.jsonl must describe the same raw sample.
                dump(folder/'frames'/f'f{i:06d}'/'metadata.json',row)
                rows.append(row)
                with (folder/'frames.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                if i==0 or (i+1)%10==0:print('[capture]',spec['name'],i+1,'/',route['frames'],flush=True)
            truth=measured_truth(rows,route['frame_ms'],no_translation)
            for i,r in enumerate(truth):
                expected=target_at(spec,i,route)[2]
                if no_translation:
                    if r['displacement_m']>.001:raise ValueError('Pure rotation/static camera center moved')
                elif abs(r['alpha_x_deg']-expected)>.05 or abs(r['nominal_speed_mps']-spec['speed_mps'])>.01:
                    raise ValueError('Measured translation differs from trajectory')
                if abs(r['nominal_yaw_rate_deg_s']-spec['yaw_rate_deg_s'])>.05:raise ValueError('Measured signed yaw rate differs from target')
            dump(folder/'heading_truth.json',dict(reference='adjacent actual Scene camera poses in current frame camera coordinates; last frame backward interval',coordinate='FRD camera forward/right/down; positive world NED yaw turns camera right; heading=atan2(right,forward)',assigned_cadence_ms=route['frame_ms'],rows=truth,depth_only_for_offline_analysis=True))
            artifact['status']='completed';dump(folder/'completion.json',dict(complete=True,model_accuracy_passed=None));cases.append(dict(spec,frames=len(rows),artifact_id=artifact['id']));dump(out/'cases.json',cases)
        finally:
            if artifact['status']=='running':artifact['status']='failed'
            base.checksums(folder);register(folder,artifact)
    return dict(mode='rotation_capture',cases=cases,total_frames=sum(c['frames'] for c in cases),model_run=False,local_flow_gt_certified=False,timing='assigned104ms cadence, raw exposure times retained',notes=['Straight world path, time-varying camera heading. Pure rotation has undefined translation heading.'])

def preflight(path):
    import numpy as np
    config=load(path)
    if config.get('schema')!='mstd-airsim-rotation-controls-v1' or not re.fullmatch('[a-z0-9_]+',config.get('id','')):raise ValueError('Invalid rotation config schema/id')
    if config['yaw_rates_deg_s']!=[-1.,1.] or config['initial_translation_heading_deg']!=0:raise ValueError('v01 fixes rates at +/-1deg/s and initial heading0')
    route_path=(ROOT/config['base_route']).resolve();route_path.relative_to(ROOT)
    if sha(route_path)!=config['base_route_sha256']:raise ValueError('Base route checksum changed')
    route=load(route_path)
    if route.get('route_id')!='airsimnh_road090_s30kmh' or route['frames']!=100 or route['frame_ms']!=104 or route['warmup_frames']!=20 or abs(route['speed_mps']-30/3.6)>1e-9:raise ValueError('v01 requires reviewed road09030kmh100frame104ms protocol')
    probe=(ROOT/config['probe_run']).resolve();probe.relative_to((ROOT/'experiments/validation').resolve())
    if not load(probe/'completion.json')['complete'] or not load(probe/'restore.json')['ok'] or not load(probe/'summary.json')['geometric_flatness_passed']:raise ValueError('Probe incomplete/failed')
    if load(probe/'plan.json')['route_sha256']!=sha(route_path):raise ValueError('Probe belongs to a different trajectory')
    # Verify the entire copied probe; no trusting a success flag alone.
    for name,digest in load(probe/'checksums.json').items():
        file=(probe/name).resolve();file.relative_to(probe)
        if sha(file)!=digest:raise ValueError('Probe evidence hash mismatch: '+name)
    source=(ROOT/route['source_survey']).resolve();source.relative_to((ROOT/'experiments/validation').resolve())
    if sha(source/'summary.json')!=route['source_summary_sha256'] or sha(ROOT/route['settings'])!=route['settings_sha256']:raise ValueError('Survey/settings mismatch')
    if not load(source/'completion.json')['complete'] or not load(source/'restore.json')['ok']:raise ValueError('Source survey incomplete')
    child=load(source/route['source_child']/'summary.json');anchor=next(x for x in child['candidate_views'] if x['label']==route['candidate_label'])
    if abs(child['requested_height_m']-route['height_m'])>.001 or abs(anchor['road_yaw_candidate_deg']-route['road_yaw_deg'])>.05:raise ValueError('Survey anchor differs')
    for registry in ['input/registry.csv','experiments/registry.csv']:(ROOT/registry).read_text(encoding='utf-8-sig')
    parents=[source.name,probe.name]
    plan=dict(config=config,config_sha256=sha(path),base_route=route,base_route_sha256=sha(route_path),anchor=anchor,source_run_ids=parents,width=640,height=192,cases=specs(config,route),frame_ms=104,frames_per_condition=100,total_frames=600,route_length_m=85.8,end_heading_by_case={s['name']:target_at(s,99,route)[2] if s['speed_mps'] else None for s in specs(config,route)},GT_inference=False,model_run=False,warning='Yaw varies, so translation heading varies; no translation heading for pure rotation. Not constant-heading or curved vehicle turn test.')
    return config,route,anchor,plan,np

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=ROOT/'configs/airsim/airsimnh_road090_yaw1_v01.json');p.add_argument('--plan-only',action='store_true');p.add_argument('--no-preview',action='store_true');args=p.parse_args(argv)
    try:
        config,route,anchor,plan,np=preflight(args.config)
        if args.plan_only:print(json.dumps(plan,indent=2));return 0
        import airsim,cv2
    except Exception as e:print('[ERROR] preflight:',e,file=sys.stderr);return 2
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f');out=ROOT/'experiments/validation'/f'{stamp}__{config["id"]}_capture__airsim_rpc__r01';out.mkdir(parents=True,exist_ok=False)
    dump(out/'plan.json',plan);dump(out/'completion.json',dict(complete=False));dump(out/'settings_snapshot.json',load(ROOT/route['settings']))
    for file in ['collect_airsim_rotation.py','collect_airsim_heading.py','survey_airsim_road.py','validate_airsim_capture.py','render_airsim_preview.py']:shutil.copy2(Path(__file__).with_name(file),out/(Path(file).stem+'_snapshot.py'))
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=plan['source_run_ids'],stimulus_ids=[],input_paths=[config['base_route'],config['probe_run']],input_sha256=sha(args.config),notes='Six matched translation/yaw controls; native PNG/depth/actual poses, assigned cadence; no model acceptance.')
    dump(out/'artifact.json',artifact);print('[output]',out,flush=True);code=0
    try:
        client=airsim.VehicleClient(ip='127.0.0.1',port=41451,timeout_value=20)
        if not client.ping():raise RuntimeError('AirSim not running')
        session=base.Session(client,airsim,np,cv2,route,anchor,out)
        try:
            client.simPause(True);result=capture_cases(session,out,config);dump(out/'summary.json',result)
        finally:
            if not session.restore():print('[ERROR] inspect restore.json',file=sys.stderr)
        if not load(out/'restore.json')['ok']:raise RuntimeError('Scene restoration failed')
        if not args.no_preview:
            for case in result['cases']:subprocess.run([sys.executable,str(Path(__file__).with_name('render_airsim_preview.py')),'--run',str(out/case['name']),'--scale','1','--slow-hold','2','--repeats','1'],check=True)
        artifact['status']='completed';dump(out/'completion.json',dict(complete=True,model_accuracy_passed=None));print('[completed]',out,flush=True)
    except (Exception,KeyboardInterrupt) as e:
        code=1;artifact['status']='failed';dump(out/'error.json',dict(type=type(e).__name__,message=str(e)));print('[ERROR]',e,'evidence retained',out,file=sys.stderr)
    finally:base.checksums(out);register(out,artifact)
    return code

if __name__=='__main__':sys.exit(main())
