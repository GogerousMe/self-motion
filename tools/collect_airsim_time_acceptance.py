"""Independent motion-condition collection, variable yaw and nonzero heading."""
import argparse,json,math,re,sys,shutil,subprocess
from pathlib import Path
from datetime import datetime,timezone,timedelta
import collect_airsim_rotation as previous
ROOT=previous.ROOT;load=previous.load;dump=previous.dump;sha=previous.sha

def schedule(config,spec,index,frame_ms):
    t=index*frame_ms/1000
    if spec['profile']=='constant':return spec['yaw_rate_deg_s'],spec['yaw_rate_deg_s']*t
    knots=spec['knots_frames'];rates=spec['rates_deg_s'];integral=0.;rate=rates[-1];dt=frame_ms/1000
    for a,b,va,vb in zip(knots,knots[1:],rates,rates[1:]):
        if index>=b:integral+=(va+vb)/2*(b-a)*dt
        elif index>=a:
            u=(index-a)/(b-a);span=(b-a)*dt
            blend=u*u*(3-2*u) if spec['ramp_shape']=='smoothstep' else u
            area=u**3-.5*u**4 if spec['ramp_shape']=='smoothstep' else .5*u*u
            rate=va+(vb-va)*blend;integral+=span*(va*u+(vb-va)*area);break
    return rate,integral

def target(config,spec,index,route):
    rate,angle=schedule(config,spec,index,route['frame_ms']);speed=route['speed_mps'] if spec['speed_mode']=='road' else 0.;t=index*route['frame_ms']/1000
    return t,speed*t,spec['initial_heading_deg']-angle,rate

def interval_rate(config,spec,index,route):
    lo,hi=(index,index+1) if index+1<route['frames'] else (index-1,index)
    return -(target(config,spec,hi,route)[2]-target(config,spec,lo,route)[2])/(route['frame_ms']/1000)

def preflight(path):
    config=load(path)
    if config.get('schema')!='mstd-airsim-time-acceptance-v1' or not re.fullmatch('[a-z0-9_]+',config.get('id','')):raise ValueError('Wrong holdout schema/id')
    reference=(ROOT/config['reference_config']).resolve();reference.relative_to(ROOT)
    if sha(reference)!=config['reference_config_sha256']:raise ValueError('Reference capture configuration changed')
    _,route,anchor,oldplan,np=previous.preflight(reference)
    from time_interface_acceptance import validate_protocol,verify_freeze
    validate_protocol(config,route);verify_freeze()
    names=[];ranges={}
    for case in config['cases']:
        name=case['name'];names.append(name)
        if not re.fullmatch('[a-z0-9_]+',name) or case['phase'] not in ['static','translation','rotation','translation_rotation'] or case['speed_mode'] not in ['zero','road']:raise ValueError('Invalid case identity/phase/speed')
        if case['profile'] not in ['constant','waveform']:raise ValueError('Unsupported waveform')
        moving=case['phase'] in ['translation','translation_rotation']
        if moving!=(case['speed_mode']=='road'):raise ValueError('Motion phase/speed mismatch')
        values=[target(config,case,i,route) for i in range(route['frames'])];head=[v[2] for v in values];rates=[v[3] for v in values]
        if not all(math.isfinite(v) for v in head+rates) or max(abs(v) for v in head)>15 or max(abs(v) for v in rates)>2:raise ValueError('Outside reviewed view/rate envelope')
        if case['phase'] in ['static','translation'] and max(abs(v) for v in rates)>1e-12:raise ValueError('No-rotation control has rotation')
        ranges[name]=dict(camera_relative_view_heading_range_deg=[min(head),max(head)],translation_heading_defined=moving,yaw_rate_range_deg_s=[min(rates),max(rates)],end_heading_deg=head[-1] if moving else None)
    if len(names)!=11 or len(set(names))!=11:raise ValueError('Eleven unique acceptance cases required')
    plan=dict(config=config,config_sha256=sha(path),base_route=route,anchor=anchor,source_run_ids=oldplan['source_run_ids'],width=640,height=192,frames_per_condition=100,total_frames=1100,frame_ms=104,route_length_m=85.8,condition_ranges=ranges,GT_inference=False,model_run=False,frozen_contract_status='Local declared hashes recorded; collection does not require inference modules installed. Evaluation must verify them before scoring.',notes='New motion conditions, same map/path. Commanded rates instantaneous; measured adjacent-pose rate compared to exact interval-average schedule, not current-frame instantaneous command.')
    return config,route,anchor,plan,np

def capture_cases(session,out,config):
    route=session.route;cases=[]
    for spec in config['cases']:
        name=spec['name'];folder=out/name;folder.mkdir(exist_ok=False);no_translation=spec['speed_mode']=='zero'
        artifact=dict(schema='mstd-artifact-v1',id=out.name+'__'+name,kind='validation',status='running',parent_run_ids=[out.name],stimulus_ids=[],input_paths=[out.relative_to(ROOT).as_posix()],input_sha256=sha(out/'plan.json'),notes='Time-interface independent acceptance, native PNG/depth/actual poses; no model inference, no parameter adaptation.')
        dump(folder/'artifact.json',artifact);dump(folder/'completion.json',dict(complete=False));dump(folder/'plan.json',dict(parameters=dict(frame_ms=104,heading_deg=spec['initial_heading_deg'],height=192,width=640),sequence_frames=100,warmup_frames=20,condition=spec,timing='assigned offline cadence; raw exposure timestamps retained'))
        rows=[]
        try:
            for i in range(route['frames']):
                t,distance,heading,rate=target(config,spec,i,route);session.place(distance,heading);row,_,_=session.capture(folder/'frames'/f'f{i:06d}',i,spec['phase'],distance,heading,t)
                row.update(heading_deg=None if no_translation else heading,rotation_command_deg_s=rate,commanded_interval_yaw_rate_deg_s=interval_rate(config,spec,i,route),camera_yaw_target_deg=route['road_yaw_deg']-heading,translation_heading_defined=not no_translation)
                dump(folder/'frames'/f'f{i:06d}'/'metadata.json',row);rows.append(row)
                with (folder/'frames.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                if i==0 or (i+1)%10==0:print('[capture]',name,i+1,'/',route['frames'],flush=True)
            truth=previous.measured_truth(rows,route['frame_ms'],no_translation)
            for i,r in enumerate(truth):
                expected_heading=target(config,spec,i,route)[2];expected_rate=interval_rate(config,spec,i,route)
                if no_translation:
                    if r['displacement_m']>.001 or r['alpha_x_deg'] is not None:raise ValueError('No-translation camera center moved')
                elif abs(r['alpha_x_deg']-expected_heading)>.05 or abs(r['nominal_speed_mps']-route['speed_mps'])>.01:raise ValueError('Returned translation differs')
                if abs(r['nominal_yaw_rate_deg_s']-expected_rate)>.05:raise ValueError('Returned interval yaw differs')
            dump(folder/'heading_truth.json',dict(reference='adjacent actual Scene camera poses, current camera axes; last sample backward interval',assigned_cadence_ms=104,rows=truth,GT_for_offline_scoring_only=True));artifact['status']='completed';dump(folder/'completion.json',dict(complete=True,model_accuracy_passed=None));cases.append(dict(spec,frames=len(rows),artifact_id=artifact['id'],speed_mps=0. if no_translation else route['speed_mps']));dump(out/'cases.json',cases)
        finally:
            if artifact['status']=='running':artifact['status']='failed'
            previous.base.checksums(folder);previous.register(folder,artifact)
    return dict(mode='rotation_time_acceptance_capture',cases=cases,total_frames=sum(c['frames'] for c in cases),model_run=False,local_flow_GT_certified=False,timing='assigned104ms, raw exposure timestamps retained')

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=ROOT/'configs/airsim/airsimnh_road090_time_acceptance_v01.json');p.add_argument('--plan-only',action='store_true');p.add_argument('--no-preview',action='store_true');args=p.parse_args(argv)
    try:
        config,route,anchor,plan,np=preflight(args.config)
        if args.plan_only:print(json.dumps(plan,indent=2));return 0
        import airsim,cv2
    except Exception as e:print('[ERROR] preflight:',e,file=sys.stderr);return 2
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f');out=ROOT/'experiments/validation'/f'{stamp}__{config["id"]}_capture__airsim_rpc__r01';out.mkdir(parents=True,exist_ok=False);dump(out/'plan.json',plan);dump(out/'completion.json',dict(complete=False));dump(out/'settings_snapshot.json',load(ROOT/route['settings']))
    for name in ['collect_airsim_time_acceptance.py','collect_airsim_rotation.py','collect_airsim_heading.py','survey_airsim_road.py','validate_airsim_capture.py','render_airsim_preview.py']:shutil.copy2(Path(__file__).with_name(name),out/(Path(name).stem+'_snapshot.py'))
    shutil.copy2(ROOT/config['freeze_path'],out/'frozen_time_interface.json');shutil.copy2(ROOT/config['protocol_path'],out/'acceptance_protocol.json')
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=plan['source_run_ids'],stimulus_ids=[],input_paths=[config['reference_config']],input_sha256=sha(args.config),notes='Eleven new time-interface acceptance captures; frozen declared observer/compensation contract, no inference/adaptation.')
    dump(out/'artifact.json',artifact);print('[output]',out,flush=True);code=0
    try:
        client=airsim.VehicleClient(ip='127.0.0.1',port=41451,timeout_value=20)
        if not client.ping():raise RuntimeError('AirSim not running')
        session=previous.base.Session(client,airsim,np,cv2,route,anchor,out)
        try:client.simPause(True);result=capture_cases(session,out,config);dump(out/'summary.json',result)
        finally:
            if not session.restore():print('[ERROR] inspect restore.json',file=sys.stderr)
        if not load(out/'restore.json')['ok']:raise RuntimeError('Scene restoration failed')
        if not args.no_preview:
            for case in result['cases']:subprocess.run([sys.executable,str(Path(__file__).with_name('render_airsim_preview.py')),'--run',str(out/case['name']),'--scale','1','--slow-hold','2','--repeats','1'],check=True)
        artifact['status']='completed';dump(out/'completion.json',dict(complete=True,model_accuracy_passed=None));print('[completed]',out,flush=True)
    except (Exception,KeyboardInterrupt) as e:code=1;artifact['status']='failed';dump(out/'error.json',dict(type=type(e).__name__,message=str(e)));print('[ERROR]',e,'raw evidence retained',out,file=sys.stderr)
    finally:previous.base.checksums(out);previous.register(out,artifact)
    return code

if __name__=='__main__':sys.exit(main())
