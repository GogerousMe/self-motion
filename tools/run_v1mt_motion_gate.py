"""Fit independent motion validity with frozen direction weights; blind holdout."""
import argparse
from copy import deepcopy
from datetime import datetime,timedelta,timezone
import csv
import json
from pathlib import Path
import shutil
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.calibration import file_sha256
from mstd.learned_readout import predict,summarize_vectors
from mstd.motion_validity import SPEC,select_gate,scores,case_summaries,grade,direction_digest
from mstd.readout_calibration import load,prepare_suite,verify_suite,extract_features,open_features,make_cases
from mstd.v1_recording import dump_json
from run_mt_spatial_controls import register_run,append_index

SOURCE='experiments/validation/20261119_132840_745__v1mt_readout_run__py_rate_cuda__r01'
def stamp():return datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19]

def signature(meta):
    p=meta['protocol']
    return dict(geometry=[p['width'],p['height']],frame_ms=p['frame_ms'],center_delay_frames=p['feature_center_delay_frames'],
        v1_config=meta['v1_provenance']['config'],v1_source_hash=meta['source_hashes']['v1.py'],pool_source_hash=meta['source_hashes']['readout_pooling.py'])

def evaluate(gate,features,output):
    meta,a=open_features(features)
    if signature(meta)!=gate['feature_signature']:raise ValueError('V1 feature recipe differs from frozen gate')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    ids=np.asarray(a['case_ids.i32']);cases=meta['cases'];test=np.array([cases[int(i)]['split']=='test' for i in ids])
    if not test.any():raise ValueError('held-out test rows required')
    x=a[f'x_r{gate["direction_readout"]["radius"]}.f32'][test];y=np.asarray(a['targets.f32'][test]);testids=ids[test]
    v=predict(gate['direction_readout'],x);score=scores(gate,x)
    normal=np.linalg.norm(v,axis=1)>gate['direction_readout']['confidence_threshold']
    proposed=(score>gate['threshold'])&(np.linalg.norm(v,axis=1)>1e-12)
    moving=np.array([cases[int(i)]['moving'] for i in testids]);summary={};groups={};grades={}
    for name,accepted in [('v01_magnitude_gate',normal),('independent_validity_gate',proposed)]:
        summary[name]=summarize_vectors(v,y,moving,0,accepted)
        groups[name]=case_summaries(v,y,testids,cases,accepted);grades[name]=grade(groups[name])
    testseeds=sorted({cases[int(i)]['seed'] for i in testids})
    prohibited=set(gate['training_scene_seeds'])|set(gate['validation_scene_seeds'])
    if prohibited&set(testseeds):raise ValueError('train/validation scene leakage into evaluation')
    blind=not (set(testseeds)&set(gate['previously_seen_test_seeds']))
    checkpoint_sha=file_sha256(output.parent/'fit/gate.json') if (output.parent/'fit/gate.json').is_file() else None
    result=dict(schema='mstd-motion-validity-evaluation-v1',summary=summary,groups=groups,grades=grades,test_scene_seeds=testseeds,
        independent_scene_test=blind,regression_only=not blind,validation_passed=gate['selection']['validation_summary']['failed_total']==0,
        validity_component_validation_passed=gate['selection']['validation_summary']['failed_validity_total']==0,
        validity_component_acceptance_passed=blind and gate['selection']['validation_summary']['failed_validity_total']==0 and grades['independent_validity_gate']['failed_validity_total']==0,
        direction_parameters_sha256=direction_digest(gate['direction_readout']),direction_values_identical_between_methods=True,
        gate_threshold=gate['threshold'],test_used_for_selection=False,gate_sha256=checkpoint_sha,
        acceptance_passed=blind and gate['selection']['validation_summary']['failed_total']==0 and grades['independent_validity_gate']['failed_total']==0,
        scope='Frozen continuous direction vectors, only validity differs; not MT spikes or MSTd heading.')
    dump_json(output/'report.json',result)
    np.savez_compressed(output/'predictions.npz',vectors=v,targets=y,case_ids=testids,index=a['frame_xy_center.i32'][test],validity_score=score,v01_accepted=normal,proposed_accepted=proposed)
    text='# 独立运动有效性判据\n\n'+('独立新种子测试。' if blind else '旧测试301的回归检查，不能当作新的盲测。')+'方向权重、偏置和每个位置的预测方向保持不变，仅比较门控。\n\n'
    text+='| 门控 | 有效方向误差/° | 运动覆盖率 | 静止误报 | 失败条件数 |\n|---|---:|---:|---:|---:|\n'
    for name,s in summary.items():
        angle='无定义' if s['direction_mae_deg'] is None else f'{s["direction_mae_deg"]:.3f}'
        text+=f'| {name} | {angle} | {s["coverage"]:.2%} | {s["static_false_motion_fraction"]:.2%} | {grades[name]["failed_total"]} |\n'
    text+=f'\n验证集：整体管线未达目标{gate["selection"]["validation_summary"]["failed_total"]}个条件，其中有效性判据未达目标{gate["selection"]["validation_summary"]["failed_validity_total"]}个。整体正式通过：{result["acceptance_passed"]}；有效性组件独立通过：{result["validity_component_acceptance_passed"]}。\n'
    text+='任何一类静止误报>5%、运动条件覆盖<95%或平均方向误差>22.5°都视为该条件未通过。低总平均不代替逐条件验收。\n'
    (output/'REPORT.md').write_text(text,encoding='utf-8')
    return result

def new_holdout(gate,no_preview):
    p=deepcopy(gate['calibration_protocol']);p['profile']='motion_gate_holdout';p['seeds']=dict(train=[],validation=[],test=[401,402])
    sid=f'v1mt_motion_gate_holdout__{p["width"]}x{p["height"]}__f{p["frames"]:06d}__dt50ms__v01__t{stamp()}'
    folder=ROOT/'input/stimuli/texture'/sid
    for path in [ROOT/'input/registry.csv',ROOT/'experiments/registry.csv']:
        with path.open(encoding='utf-8-sig',newline='') as stream:list(csv.DictReader(stream))
    manifest=prepare_suite(folder,p,progress_every=25);verify_suite(folder/'manifest.json')
    for c in manifest['cases']:
        append_index(ROOT/'input/registry.csv',dict(path=(folder/c['stimulus']).relative_to(ROOT).as_posix(),width=p['width'],height=p['height'],frames=p['frames'],channels=1,
            sha256=c['stimulus_sha256'],scope='reusable'),['path','width','height','frames','channels','sha256','scope'])
    register_run(folder,dict(schema='mstd-artifact-v1',id=sid,kind='stimulus',status='completed',parent_run_ids=[gate['fit_run_id']],stimulus_ids=[sid],
        notes='Prespecified scene seeds401/402; test-only bundle, frozen v01 directions and v02 validity.',
        frozen_direction_digest=gate['direction_digest'],
        manifest_sha256=file_sha256(folder/'manifest.json'),source_sha256=file_sha256(ROOT/'src/mstd/readout_calibration.py')))
    if not no_preview:
        from calibrate_v1mt_readout import preview
        preview(folder,manifest)
    return folder/'manifest.json'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['fit','evaluate','holdout'])
    parser.add_argument('--source-run',type=Path,default=ROOT/SOURCE)
    parser.add_argument('--gate',type=Path);parser.add_argument('--features',type=Path)
    parser.add_argument('--backend',choices=['numpy','torch'],default='torch');parser.add_argument('--device',default='cuda')
    parser.add_argument('--no-preview',action='store_true');parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args();source=args.source_run.resolve()
    if args.command!='fit' and args.gate is None:parser.error('--gate required')
    if args.command=='evaluate' and args.features is None:parser.error('--features required')
    if args.plan_only:
        print(json.dumps(dict(command=args.command,source=str(source),fixed_protocol=SPEC,new_scene_seeds=[401,402],
            expected_holdout_cases=332,expected_holdout_frames=13280,direction_weights_frozen=True),indent=2));return
    if args.command=='holdout' and args.backend=='torch':
        import torch
        torch.set_num_threads(1)
        if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no CPU fallback')
    if args.command=='holdout' and args.backend=='numpy' and args.device!='cpu':parser.error('NumPy requires --device cpu')
    token='cuda' if args.command=='holdout' and args.device.startswith('cuda') else 'cpu'
    rid=f'{stamp()}__v1mt_motion_gate_{args.command}__py_rate_{token}__r01';out=ROOT/'experiments/validation'/rid;out.mkdir(parents=True,exist_ok=False)
    files=['src/mstd/motion_validity.py','tools/run_v1mt_motion_gate.py','src/mstd/learned_readout.py','src/mstd/readout_calibration.py','src/mstd/v1.py','src/mstd/readout_pooling.py']
    artifact=dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='running',parent_run_ids=[source.name] if args.command=='fit' else [],stimulus_ids=[],
        notes='Independent motion validity; v01 direction parameters frozen. No KITTI or heading training.',
        source_hashes={f:file_sha256(ROOT/f) for f in files},command=[sys.executable,*sys.argv])
    for f in files:
        dest=out/'source_snapshot'/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/f,dest)
    dump_json(out/'artifact.json',artifact);dump_json(out/'plan.json',dict(protocol=SPEC,new_scene_seeds=[401,402]))
    try:
        if args.command=='fit':
            meta,a=open_features(source/'features');base=load(source/'fit/readout.json');original_sha=file_sha256(source/'fit/readout.json')
            if file_sha256(source/'features/metadata.json')!=base['feature_metadata_sha256']:raise ValueError('direction model and source features differ')
            def progress(row):print(f'[gate] {row["feature_mode"]} ridge={row["regularization"]}: val_failed={row["failed_total"]}, worst_coverage={row["worst_motion_coverage"]:.3f}, static_max={row["worst_static_false_motion"]:.3f}',flush=True)
            gate=select_gate(a[f'x_r{base["radius"]}.f32'],a['targets.f32'],a['case_ids.i32'],meta['cases'],base,progress=progress)
            gate.update(feature_signature=signature(meta),calibration_protocol=meta['protocol'],base_readout_sha256=original_sha,
                training_scene_seeds=meta['protocol']['seeds']['train'],validation_scene_seeds=meta['protocol']['seeds']['validation'],previously_seen_test_seeds=meta['protocol']['seeds']['test'],
                base_feature_metadata_sha256=file_sha256(source/'features/metadata.json'),fit_run_id=rid,base_run_id=source.name)
            (out/'fit').mkdir();dump_json(out/'fit/gate.json',gate);dump_json(out/'fit/selection.json',gate['selection'])
            assert file_sha256(source/'fit/readout.json')==original_sha
            result=evaluate(gate,source/'features',out/'regression_301')
            artifact.update(input_paths=[str(source/'features'),str(source/'fit/readout.json')],base_readout_sha256=original_sha,
                feature_metadata_sha256=file_sha256(source/'features/metadata.json'),gate_sha256=file_sha256(out/'fit/gate.json'),
                validation_passed=result['validation_passed'],validity_component_validation_passed=result['validity_component_validation_passed'],
                regression_failed=result['grades']['independent_validity_gate']['failed_total'])
        else:
            gate=load(args.gate);before=file_sha256(args.gate)
            if args.command=='holdout':
                manifest=new_holdout(gate,args.no_preview);extract_features(manifest,out/'features',args.backend,args.device)
                features=out/'features';artifact.update(stimulus_ids=[manifest.parent.name],input_paths=[str(manifest)])
            else:features=args.features
            result=evaluate(gate,features,out/'evaluation');result['gate_sha256']=before;dump_json(out/'evaluation/report.json',result)
            assert file_sha256(args.gate)==before
            artifact.update(parent_run_ids=[gate.get('fit_run_id',args.gate.parent.parent.name)],gate_sha256=before,acceptance_passed=result['acceptance_passed'],validity_component_acceptance_passed=result['validity_component_acceptance_passed'])
        artifact['status']='completed';print(json.dumps(dict(output=str(out),validation=result['validation_passed'],validity_component_validation=result['validity_component_validation_passed'],summary=result['summary'],grades=result['grades'],independent_test=result['independent_scene_test']),indent=2))
    except BaseException as error:
        artifact.update(status='failed',error=repr(error));raise
    finally:register_run(out,artifact)

if __name__=='__main__':main()
