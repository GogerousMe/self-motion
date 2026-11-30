"""Prepare, extract, fit and evaluate an independent V1 direction readout."""
import argparse
import csv
from datetime import datetime,timedelta,timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.readout_calibration import protocol,make_cases,prepare_suite,verify_suite,extract_features,open_features,load
from mstd.learned_readout import select_readout,predict,summarize_vectors,UNITS,weighted_quantile
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json,iter_stimulus
from run_mt_spatial_controls import append_index,register_run

def stamp():return datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19]

def preview(folder,manifest,executable=None):
    from PIL import Image,ImageDraw
    executable=executable or shutil.which('ffmpeg')
    if not executable and os.name=='nt' and Path('D:/app/msy64/ucrt64/bin/ffmpeg.exe').is_file():executable='D:/app/msy64/ucrt64/bin/ffmpeg.exe'
    if not executable:raise FileNotFoundError('ffmpeg required for MP4 preview; install ffmpeg or use --no-preview')
    directory=folder/'preview';directory.mkdir()
    output=directory/'stimuli.mp4';p=manifest['protocol'];selected=[]
    # Show all eight directions in each texture family, plus static controls.
    speed=.5 if .5 in p['speeds'] else p['speeds'][-1]
    for kind in ['texture','dots']:
        for angle in p['train_directions']:
            selected.append(next(c for c in manifest['cases'] if c['kind']==kind and c['moving'] and c['angle_deg']==angle and c['speed_px_frame']==speed))
        for photo in ['steady','contrast','brightness']:
            selected.append(next(c for c in manifest['cases'] if c['kind']==kind and not c['moving'] and c['photometric']==photo))
    args=[str(executable),'-hide_banner','-loglevel','error','-f','rawvideo','-pixel_format','rgb24','-video_size','320x352','-framerate',str(1000/p['frame_ms']),'-i','-',
          '-an','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
    process=subprocess.Popen(args,stdin=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    try:
        for c in selected:
            for f,image in iter_stimulus(folder/c['stimulus']):
                canvas=Image.new('RGB',(320,352),'black');canvas.paste(Image.fromarray(image).resize((320,320),Image.Resampling.NEAREST),(0,32))
                title=f"{c['kind']} {c['angle_deg']}deg {c['speed_px_frame']}px/f {c['photometric']} f{f}"
                ImageDraw.Draw(canvas).text((4,8),title,fill='white');process.stdin.write(canvas.tobytes())
        process.stdin.close();error=process.stderr.read().decode(errors='replace');code=process.wait(timeout=60)
        if code:raise RuntimeError('ffmpeg: '+error)
    finally:
        if process.poll() is None:process.kill();process.wait()
    dump_json(directory/'metadata.json',dict(file=output.name,cases=[c['id'] for c in selected],frame_ms=p['frame_ms'],input_only=True))

def prepare(profile,no_preview=False):
    p=protocol(profile);sid=f'v1mt_readout_{profile}__{p["width"]}x{p["height"]}__f{p["frames"]:06d}__dt50ms__v01__t{stamp()}'
    folder=ROOT/'input/stimuli/texture'/sid
    # Read both registries before creating artifacts.
    for path in [ROOT/'input/registry.csv',ROOT/'experiments/registry.csv']:
        with path.open(encoding='utf-8-sig',newline='') as stream:list(csv.DictReader(stream))
    m=prepare_suite(folder,p,progress_every=25);verify_suite(folder/'manifest.json')
    artifact=dict(schema='mstd-artifact-v1',id=sid,kind='stimulus',status='completed',parent_run_ids=[],stimulus_ids=[sid],
        input_paths=[],notes='Independent generated translation calibration; split by scene seed, dense texture/visible dot masks.',
        manifest_sha256=file_sha256(folder/'manifest.json'),source_sha256=file_sha256(ROOT/'src/mstd/readout_calibration.py'))
    dump_json(folder/'artifact.json',artifact)
    for c in m['cases']:
        append_index(ROOT/'input/registry.csv',dict(path=(folder/c['stimulus']).relative_to(ROOT).as_posix(),width=p['width'],height=p['height'],frames=p['frames'],channels=1,
            sha256=c['stimulus_sha256'],scope='fixture' if profile=='smoke' else 'reusable'),['path','width','height','frames','channels','sha256','scope'])
    register_run(folder,artifact)
    if not no_preview:preview(folder,m)
    print(f'[prepare] {len(m["cases"])} cases, {len(m["cases"])*p["frames"]} frames: {folder}',flush=True)
    return folder/'manifest.json'

def fit(features,output):
    m,a=open_features(features);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    model=select_readout({r:a[f'x_r{r}.f32'] for r in m['protocol']['radii']},a['targets.f32'],a['case_ids.i32'],m['cases'],
        m['protocol']['regularizations'],m['protocol']['static_loss_fraction'])
    model.update(feature_metadata_sha256=file_sha256(Path(features)/'metadata.json'),manifest_sha256=m['manifest_sha256'],
        feature_units=m['units'],feature_recipe='sum three V1 scales, fixed spatial mean, training-only linear scaling folded into weights',
        feature_center_delay_frames=m['protocol']['feature_center_delay_frames'],source_code_sha256=file_sha256(ROOT/'src/mstd/learned_readout.py'))
    dump_json(out/'readout.json',model);dump_json(out/'selection.json',model['selection'])
    print(f'[fit] radius={model["radius"]}, ridge={model["regularization"]}, gate={model["confidence_threshold"]:.5g}',flush=True)
    return out/'readout.json'

def evaluate(features,model_path,output):
    m,a=open_features(features);model=load(model_path);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    if file_sha256(Path(features)/'metadata.json')!=model['feature_metadata_sha256']:raise ValueError('feature/model provenance mismatch')
    ids=np.asarray(a['case_ids.i32']);cases=m['cases'];test=np.array([cases[int(i)]['split']=='test' for i in ids]);val=np.array([cases[int(i)]['split']=='validation' for i in ids]);moving=np.array([cases[int(i)]['moving'] for i in ids])
    x=a[f'x_r{model["radius"]}.f32'];target=a['targets.f32'];v=predict(model,x[test]);testids=ids[test]
    # Legacy projection is loaded only for evaluation, never for feature fitting.
    from mstd.projection import load_projection
    legacy=load_projection(ROOT/'configs/v1_projection.json');w=np.asarray(legacy.weights)*legacy.gain*1.5
    def old_vectors(values):
        drive=np.maximum(np.asarray(values,dtype=np.float64)@w,0);activity=drive/(1+drive.sum(axis=1,keepdims=True))
        vectors=activity@UNITS;coherence=np.linalg.norm(vectors,axis=1)/np.maximum(activity.sum(axis=1),1e-12)
        return vectors,coherence
    old,coh=old_vectors(x[test]);oldval,cohval=old_vectors(x[val]);valstatic=~moving[val]
    oldthreshold=weighted_quantile(np.where(cohval[valstatic]>=.2,np.linalg.norm(oldval[valstatic],axis=1),0),np.ones(valstatic.sum()),.95)
    methods={'learned':(v,model['confidence_threshold'],None),'legacy_original_gate':(old,.02,coh>=.2),'legacy_matched_static_gate':(old,oldthreshold,coh>=.2)}
    stats={};groups=[]
    for method,(vectors,threshold,override) in methods.items():
        stats[method]=summarize_vectors(vectors,target[test],moving[test],threshold,override)
        for ci in np.unique(testids):
            mask=testids==ci;c=cases[int(ci)]
            s=summarize_vectors(vectors[mask],target[test][mask],moving[test][mask],threshold,override[mask] if override is not None else None)
            groups.append(dict(method=method,case_id=c['id'],kind=c['kind'],moving=c['moving'],speed=c['speed_px_frame'],angle=c['angle_deg'],photometric=c['photometric'],**s))
    paired={}
    for method in ['legacy_original_gate','legacy_matched_static_gate']:
        oldvector,oldgate,oldmask=methods[method]
        common=(np.linalg.norm(v,axis=1)>model['confidence_threshold'])&(np.linalg.norm(oldvector,axis=1)>oldgate)&oldmask&moving[test]
        first=summarize_vectors(v,target[test],moving[test],0,common)
        second=summarize_vectors(oldvector,target[test],moving[test],0,common)
        paired[method]=dict(common_moving_samples=int(common.sum()),learned_mae_deg=first['direction_mae_deg'],legacy_mae_deg=second['direction_mae_deg'])
    learned=[g for g in groups if g['method']=='learned'];failed=[]
    for g in learned:
        ok=(g['direction_mae_deg'] is not None and g['direction_mae_deg']<=22.5 and g['coverage']>=.95) if g['moving'] else g['static_false_motion_fraction']<=.05
        if not ok:failed.append(g['case_id'])
    result=dict(schema='v1mt-readout-evaluation-v1',profile=m['protocol']['profile'],model_sha256=file_sha256(model_path),
        model_path=str(Path(model_path).resolve()),feature_metadata_sha256=model['feature_metadata_sha256'],
        selection_frozen_before_test=True,test_used_for_selection=False,summary=stats,paired_valid=paired,groups=groups,failed_cases=failed,
        engineering_targets=m['protocol']['acceptance'],acceptance_passed=None if m['protocol']['profile']=='smoke' else not failed,
        acceptance_scope='Smoke verifies plumbing only; full requires every held-out case to meet angle/coverage or static FP targets. No heading or spiking acceptance in this stage.',
        legacy_scope='Same preprojection feature radius as learned model. Not a replay of production post-readout pooling. Includes fixed legacy gate and validation-static-calibrated gate.',
        prediction_units='dimensionless direction evidence; not Hz or speed',legacy_matched_threshold=oldthreshold,
        legacy_projection_sha256=file_sha256(ROOT/'configs/v1_projection.json'),legacy_projection='motionProj1',legacy_input_weight=1.5,
        coordinates='x-right_y-down; degrees clockwise from right')
    dump_json(out/'report.json',result)
    np.savez_compressed(out/'test_predictions.npz',vectors=v,case_ids=testids,targets=target[test],index=a['frame_xy_center.i32'][test],accepted=np.linalg.norm(v,axis=1)>model['confidence_threshold'])
    text='# 独立V1方向读出评分\n\n'+f'配置：{result["profile"]}。本表评价连续局部方向读出，未评价脉冲MT或MSTd航向。\n\n'
    text+='| 方法 | 有效方向平均误差/° | 运动覆盖率 | 静止误报率 |\n|---|---:|---:|---:|\n'
    method_names={'learned':'新读出','legacy_original_gate':'旧矩阵，原门控','legacy_matched_static_gate':'旧矩阵，验证集静止标定门控'}
    for k,s in stats.items():
        angle='无定义' if s['direction_mae_deg'] is None else f'{s["direction_mae_deg"]:.3f}'
        text+=f'| {method_names[k]} | {angle} | {s["coverage"]:.1%} | {s["static_false_motion_fraction"]:.1%} |\n'
    conclusion='小样本流程验证，不作为正式验收' if result['profile']=='smoke' else ('通过' if result['acceptance_passed'] else '未通过')
    text+=f'\n结论：{conclusion}。逐条件未达目标：{len(failed)}/{len(learned)}。\n\n'
    for k,pair in paired.items():
        text+=f'与{method_names[k]}共同有效的运动样本：{pair["common_moving_samples"]}；新／旧误差：{pair["learned_mae_deg"]}° / {pair["legacy_mae_deg"]}°。\n\n'
    text+='report.json保留全部方向、速度、纹理和静止分组。角度较小但覆盖率不足仍属于未通过；拒绝输出不能当作0°正确。静止门控只在验证集标定，两模型测试集误报率不保证相等。\n'
    (out/'REPORT.md').write_text(text,encoding='utf-8');print(json.dumps(dict(evaluation=str(out),summary=stats,acceptance_passed=result['acceptance_passed']),indent=2),flush=True)
    return result

def execute(args):
    if args.plan_only:
        if args.manifest is not None:
            existing=verify_suite(args.manifest);p=existing['protocol'];cases=existing['cases']
        elif args.features is not None:
            existing=load(args.features/'metadata.json');p=existing['protocol'];cases=existing['cases']
        else:p=protocol(args.profile);cases=make_cases(p)
        print(json.dumps(dict(command=args.command,protocol=p,cases=len(cases),input_frames=len(cases)*p['frames'],
            maximum_samples=len(cases)*(p['frames']-p['warmup_frames'])*p['samples_per_frame'],backend=args.backend,device=args.device,
            stage='Independent continuous readout; no production configuration changed'),indent=2));return
    if args.command=='prepare':prepare(args.profile,args.no_preview);return
    manifest=args.manifest
    if args.command=='run' and manifest is None:manifest=prepare(args.profile,args.no_preview)
    token='cuda' if args.command in ('run','extract') and args.device.startswith('cuda') else 'cpu'
    rid=f'{stamp()}__v1mt_readout_{args.command}__py_rate_{token}__r01'
    actual_profile=args.profile
    if args.features is not None:actual_profile=load(args.features/'metadata.json')['protocol']['profile']
    if manifest is not None:
        checked=verify_suite(manifest)
        actual_profile=checked['protocol']['profile']
    out=ROOT/'experiments'/('scratch' if actual_profile=='smoke' else 'validation')/rid
    out.mkdir(parents=True,exist_ok=False)
    artifact=dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='running',parent_run_ids=[],stimulus_ids=[],
        input_paths=[],notes='Independent supervised V1 direction readout; no legacy initialization or production model changes.',
        command=[sys.executable,*sys.argv],execution=dict(feature_backend=args.backend,feature_device=args.device,
            fitting_backend='numpy',fitting_device='cpu'),
        source_hashes={str(p.relative_to(ROOT)):file_sha256(p) for p in [ROOT/'src/mstd/learned_readout.py',ROOT/'src/mstd/readout_calibration.py',Path(__file__)]})
    for relative in ['src/mstd/v1.py','src/mstd/readout_pooling.py','src/mstd/localization.py','src/mstd/calibration.py','src/mstd/projection.py']:
        artifact['source_hashes'][relative]=file_sha256(ROOT/relative)
    for relative in artifact['source_hashes']:
        destination=out/'source_snapshot'/relative;destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/relative,destination)
    dump_json(out/'artifact.json',artifact)
    try:
        features=args.features
        if args.command in ('run','extract'):
            if manifest is None:raise ValueError('--manifest is required')
            metadata=extract_features(manifest,out/'features',args.backend,args.device,args.progress_every);features=out/'features'
            artifact.update(parent_run_ids=[Path(manifest).parent.name],stimulus_ids=[Path(manifest).parent.name],input_paths=[str(manifest)],input_sha256=metadata['manifest_sha256'])
        if args.command in ('run','fit'):
            if features is None:raise ValueError('--features is required')
            model=fit(features,out/'fit')
        else:model=args.readout
        if args.command in ('run','evaluate'):
            if features is None or model is None:raise ValueError('--features and --readout required')
            result=evaluate(features,model,out/'evaluation');artifact['acceptance_passed']=result['acceptance_passed']
        if features is not None and args.command in ('fit','evaluate'):artifact.update(parent_run_ids=[Path(features).parent.name],input_paths=[str(features)],feature_metadata_sha256=file_sha256(Path(features)/'metadata.json'))
        artifact['status']='completed'
    except BaseException as error:
        artifact.update(status='failed',error=repr(error));raise
    finally:register_run(out,artifact)
    print(f'[complete] {out}',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','extract','fit','evaluate','run'])
    parser.add_argument('--profile',choices=['smoke','full'],default='full')
    parser.add_argument('--backend',choices=['numpy','torch'],default='torch');parser.add_argument('--device',default='cuda')
    parser.add_argument('--manifest',type=Path);parser.add_argument('--features',type=Path);parser.add_argument('--readout',type=Path)
    parser.add_argument('--no-preview',action='store_true');parser.add_argument('--plan-only',action='store_true');parser.add_argument('--progress-every',type=int,default=10)
    args=parser.parse_args()
    if args.progress_every<=0:parser.error('positive progress interval required')
    if args.backend=='numpy' and args.device!='cpu':parser.error('NumPy requires --device cpu')
    if args.backend=='torch' and not args.plan_only and args.command in ('run','extract'):
        import torch
        torch.set_num_threads(1)
        if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no CPU fallback')
    execute(args)

if __name__=='__main__':main()
