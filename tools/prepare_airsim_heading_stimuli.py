"""Build auditable grayscale DAT suites from original AirSim PNGs, never MP4.

All frames retained. The assigned trajectory cadence is distinct from raw image
timestamps. This tool prepares stimuli; no model inference or local flow GT.
"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mstd.calibration import STIM_SIGNATURE, file_sha256, inspect_stimulus


def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def dump(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def route_name(route):
    name=route.get('route_id','airsimnh_road180')
    expected={'airsimnh_road180':180.,'airsimnh_road090':90.,'airsimnh_road090_s30kmh':90.,'airsimnh_road180_s30kmh':180.}
    if name not in expected or route.get('road_yaw_deg',180. if 'route_id' not in route else None)!=expected[name]:
        raise ValueError('Unsupported route identity/yaw; road090 and road180 must stay separate')
    speed=30/3.6 if name.endswith('_s30kmh') else 3.
    if ('speed_mps' in route and not math.isclose(route['speed_mps'],speed,abs_tol=1e-9)) or (name.endswith('_s30kmh') and 'speed_mps' not in route):
        raise ValueError('Route identity and nominal speed disagree')
    return name


def append_index(path,row,key):
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;known={r[key] for r in reader}
    if row[key] in known:raise ValueError('Already registered: '+str(row[key]))
    with path.open('a',encoding='utf-8',newline='') as f:
        csv.DictWriter(f,fieldnames=fields).writerow({k:row.get(k,'') for k in fields})


def register_capture_sources(source,cases):
    """Index copied server evidence if absent; never change original artifacts."""
    index=ROOT/'experiments/registry.csv'
    with index.open(encoding='utf-8-sig',newline='') as f:known={r['id'] for r in csv.DictReader(f)}
    for folder in [source]+[source/c['name'] for c in cases]:
        a=load(folder/'artifact.json')
        if a['id'] not in known:
            append_index(index,dict(id=a['id'],kind=a['kind'],path=folder.relative_to(ROOT).as_posix(),status=a['status'],
                 parent_run_ids=';'.join(a['parent_run_ids']),
                 notes='Copied server AirSim capture; completion and file hashes checked during DAT preparation. No model accuracy acceptance.'),'id')
            known.add(a['id'])


def intrinsics_from_projection(matrix,width,height):
    """Restrict to observed centered FRD AirSim perspective matrix structure."""
    import numpy as np
    a=np.asarray(matrix,dtype=float)
    if a.shape!=(4,4) or not np.isfinite(a).all():raise ValueError('Invalid projection matrix')
    allowed=np.zeros((4,4),dtype=bool)
    for i,j in [(0,1),(1,2),(2,3),(3,0)]:allowed[i,j]=True
    if np.max(abs(a[~allowed]))>1e-7 or not (a[0,1]>0 and a[1,2]<0 and a[3,0]<0):
        raise ValueError('Unsupported projection structure: do not guess principal point or focal length')
    return dict(fx_px=width/2*abs(a[0,1]/a[3,0]),fy_px=height/2*abs(a[1,2]/a[3,0]),
                cx_px=(width-1)/2,cy_px=(height-1)/2)


def resize_intrinsics(k,source,target):
    sx,sy=target[0]/source[0],target[1]/source[1]
    return dict(fx_px=k['fx_px']*sx,fy_px=k['fy_px']*sy,
                cx_px=(k['cx_px']+.5)*sx-.5,cy_px=(k['cy_px']+.5)*sy-.5)


def write_dat(dat,source,rows,size):
    from PIL import Image
    from mstd.v1_recording import iter_stimulus
    expected=[]
    with dat.open('xb') as stream:
        stream.write(struct.pack('<ifiBiii',STIM_SIGNATURE,1.,5,1,*size,len(rows)))
        for row in rows:
            with Image.open(source/row['scene_path']) as image:
                if image.size!=(640,192):raise ValueError('Unexpected source PNG size')
                pixels=image.convert('L').resize(size,Image.Resampling.LANCZOS).tobytes()
            expected.append(hashlib.sha256(pixels).hexdigest());stream.write(pixels)
    info=inspect_stimulus(dat)
    if info!=dict(width=size[0],height=size[1],frames=len(rows),channels=1,type=5):
        raise RuntimeError('DAT header or file size differs')
    decoded=0
    for index,image in iter_stimulus(dat):
        if hashlib.sha256(image.tobytes()).hexdigest()!=expected[index]:raise RuntimeError('Native DAT frame differs: '+str(index))
        decoded+=1
    if decoded!=len(rows):raise RuntimeError('Native DAT frame count differs')
    return info,expected


def verify_checksums(folder):
    checks=load(folder/'checksums.json')
    for name,digest in checks.items():
        path=(folder/name).resolve();path.relative_to(folder)
        if file_sha256(path)!=digest:raise ValueError('Source checksum mismatch: '+str(path))
    return len(checks)


def make_case(bundle,source,case,rows,size,version,k,route):
    from PIL import Image
    name=case['name'];frames=len(rows);dat=bundle/(name+'.dat')
    sid=route_name(route)+'_h1p6_'+name+'__{}x{}__f{:06d}__dt104ms__gray_resize__v{:02d}'.format(*size,frames,version)
    info,pixels_sha=write_dat(dat,source,rows,size)
    native_truth=load(source/'heading_truth.json');truth=native_truth['rows']
    if len(truth)!=frames or [r['frame'] for r in truth]!=list(range(frames)):raise ValueError('Truth frame alignment differs')
    truth_name=name+'_truth.jsonl';map_name=name+'_frame_map.csv';provenance_name=name+'_source_frames.jsonl'
    # Preserve exact native pose/time evidence once per output condition, without altering it.
    (bundle/provenance_name).write_bytes((source/'frames.jsonl').read_bytes())
    dump(bundle/(name+'_native_heading_truth.json'),native_truth)
    with (bundle/truth_name).open('x',encoding='utf-8') as f:
        for row,t in zip(rows,truth):
            item=dict(frame=row['index'],input_time_s=row['index']*route['frame_ms']/1000,
                      source_frame=row['index'],source_scene_timestamp_raw=row['scene_timestamp_raw'],
                      source_depth_timestamp_raw=row['depth_timestamp_raw'],expected_heading_deg=t['alpha_x_deg'],
                      vertical_bearing_deg=t['alpha_y_deg'],nominal_speed_mps=t['nominal_speed_mps'],
                      heading_reference_lo=t['source_lo'],heading_reference_hi=t['source_hi'],
                      heading_reference='adjacent actual Scene poses; last frame uses backward interval',
                      rotation_step_deg=t['rotation_step_deg'],phase=case['phase'])
            f.write(json.dumps(item,allow_nan=False)+'\n')
    entries=[]
    for row,phash in zip(rows,pixels_sha):
        path=source/row['scene_path']
        entries.append(dict(frame=row['index'],source_frame=row['index'],input_time_s=row['index']*route['frame_ms']/1000,
              source_file=path.relative_to(ROOT).as_posix(),source_sha256=file_sha256(path),dat_frame_sha256=phash,
              source_scene_timestamp_raw=row['scene_timestamp_raw'],source_depth_timestamp_raw=row['depth_timestamp_raw'],
              source_depth_file=(source/row['depth_path']).relative_to(ROOT).as_posix()))
    with (bundle/map_name).open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(entries[0]));writer.writeheader();writer.writerows(entries)
    metadata=dict(schema='airsim-heading-stimulus-v1',stimulus_id=sid,stimulus=dat.name,stimulus_sha256=file_sha256(dat),
        **info,frame_ms=route['frame_ms'],fps=1000/route['frame_ms'],duration_ms=frames*route['frame_ms'],
        pixel_mode='gray',dtype='uint8',payload_layout='TYX',intrinsics_file='intrinsics.json',intrinsics_px=k,
        truth_file=truth_name,frame_map=map_name,source_frames_file=provenance_name,
        source_capture=source.relative_to(ROOT).as_posix(),source_width=640,source_height=192,
        source_case_artifact_id=load(source/'artifact.json')['id'],
        resize=dict(method='Pillow LANCZOS',gray_conversion='Pillow convert L',scale_x=size[0]/640,scale_y=size[1]/192,
                    pixel_center_map='u_new=(u_old+0.5)*scale-0.5',padding=False,cropping=False),
        timing=dict(kind='assigned offline trajectory cadence, not raw exposure intervals',first_to_last_s=(frames-1)*route['frame_ms']/1000,
                    source_timestamps_retained=True,frames_dropped=0,frames_interpolated=0),
        evaluation=dict(warmup_frames=route['warmup_frames'],scoring_frames_inclusive=[route['warmup_frames'],frames-1],
                        preserve_model_latency=True,gt_for_offline_scoring_only=True,constant_zero_baseline_required=True),
        heading_target_deg=None if case['phase']=='static' else case['heading_deg'],phase=case['phase'],
        notes=['DAT header contains no FPS; explicitly set frame_ms and intrinsics at model execution.',
               'Camera-static capture retains original scene/render changes; not an identical-image zero-input control.',
               'Local flow truth and dynamic-surface masking are not certified. This is not model accuracy acceptance.'])
    dump(dat.with_suffix('.dat.json'),metadata)
    preview=[]
    for index in [0,frames//2,frames-1]:
        with Image.open(source/rows[index]['scene_path']) as image:
            im=image.convert('L').resize(size,Image.Resampling.LANCZOS)
            preview.append((index,im.copy()))
    return dict(name=name,stimulus_id=sid,dat=dat.name,metadata=dat.name+'.json',truth=truth_name,frame_map=map_name,
                phase=case['phase'],heading_deg=metadata['heading_target_deg'],frames=frames,width=size[0],height=size[1],
                sha256=metadata['stimulus_sha256'],native_roundtrip=True,bytes=dat.stat().st_size),preview


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--version',type=int,default=1)
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args(argv)
    if args.version<1:parser.error('positive version required')
    try:
        import numpy as np
        import PIL
        from PIL import Image,ImageDraw
        source=args.capture.resolve();source.relative_to((ROOT/'experiments/validation').resolve())
        for path in ['input/registry.csv','experiments/registry.csv']:(ROOT/path).read_text(encoding='utf-8-sig')
        if not load(source/'completion.json')['complete'] or not load(source/'restore.json')['ok']:
            raise ValueError('Incomplete capture/restoration')
        summary=load(source/'summary.json');route=load(source/'plan.json')['route']
        if 'road_yaw_deg' not in route:raise ValueError('Capture route missing yaw')
        identity=route_name(route)
        if route['frames']!=100 or route['frame_ms']!=104 or route['height_m']!=1.6:
            raise ValueError('Exporter expects reviewed1.6m/100-frame/104ms protocol')
        source_k=intrinsics_from_projection(load(source/'camera_info.json')['scene_projection_matrix'],640,192)
        rows_by_case={}
        for case in summary['cases']:
            folder=source/case['name'];folder.resolve().relative_to(source)
            if not load(folder/'completion.json')['complete']:raise ValueError('Incomplete condition')
            rows=[json.loads(line) for line in (folder/'frames.jsonl').read_text().splitlines() if line.strip()]
            if len(rows)!=100 or [r['index'] for r in rows]!=list(range(100)):raise ValueError('Unexpected frame order/count')
            for row in rows:
                (folder/row['scene_path']).resolve().relative_to(folder)
            rows_by_case[case['name']]=rows
        sizes=[(160,48),(320,96)];bundles=[]
        for size in sizes:
            bid=identity+'__{}x{}__f000100__dt104ms__gray_resize__v{:02d}'.format(*size,args.version)
            folder=ROOT/'input/stimuli/selfmotion'/bid
            if folder.exists():raise FileExistsError('Do not overwrite existing bundle: '+str(folder))
            bundles.append((size,bid,folder))
        plan=dict(source_capture=source.relative_to(ROOT).as_posix(),source_capture_id=load(source/'artifact.json')['id'],
                  cases=[c['name'] for c in summary['cases']],sizes=sizes,frame_ms=104,frames_per_case=100,
                  source_intrinsics=source_k,target_bundles=[p.relative_to(ROOT).as_posix() for _,_,p in bundles],
                  software=dict(python=sys.version,numpy=np.__version__,pillow=PIL.__version__),
                  model_run=False,conversion='Pillow L -> LANCZOS; no MP4 pixels, crop, interpolation or frame dropping',
                  source_projection_status='centered FRD projection structure checked; pixel-center convention explicit; local flow calibration pending')
        if args.plan_only:print(json.dumps(plan,indent=2));return 0
        count=verify_checksums(source)
        plan['source_files_verified']=count
        register_capture_sources(source,summary['cases'])
    except Exception as e:print('[ERROR] preflight:',e,file=sys.stderr);return 2
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    audit=ROOT/'experiments/validation'/(stamp+'__airsimnh_dat_preparation__image_cpu__r01');audit.mkdir(parents=True,exist_ok=False)
    dump(audit/'plan.json',plan);dump(audit/'completion.json',dict(complete=False))
    (audit/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes())
    artifact=dict(schema='mstd-artifact-v1',id=audit.name,kind='validation',status='running',stimulus_ids=[],
                  input_paths=[plan['source_capture']],input_sha256=file_sha256(source/'checksums.json'),
                  parent_run_ids=[plan['source_capture_id']],notes='PNG-to-DAT preparation and native loader verification; no model run.')
    dump(audit/'artifact.json',artifact);results=[];code=0
    try:
        for size,bid,bundle in bundles:
            bundle.mkdir(parents=True,exist_ok=False);(bundle/'preview').mkdir()
            k=resize_intrinsics(source_k,(640,192),size);dump(bundle/'intrinsics.json',k)
            dump(bundle/'calibration.json',dict(source_intrinsics=source_k,target_intrinsics=k,
                 scene_projection_matrix=load(source/'camera_info.json')['scene_projection_matrix'],
                 principle='Centered pinhole pixel centers; resize maps (u+0.5)*scale-0.5',
                 source_camera_coordinates='FRD pose -> optical right/down/forward for model',
                 local_flow_calibration_certified=False,not_kitti_calibration=True))
            conditions=[];tiles=[]
            bundle_artifact=dict(schema='mstd-artifact-v1',id=bid,kind='stimulus_bundle',status='running',stimulus_ids=[],
                 input_paths=[plan['source_capture']],input_sha256=artifact['input_sha256'],
                 parent_run_ids=[plan['source_capture_id'],audit.name],notes='Six same-road AirSim gray sequences; pose heading GT for scoring only; local flow GT not certified.')
            dump(bundle/'artifact.json',bundle_artifact)
            for case in summary['cases']:
                condition,previews=make_case(bundle,source/case['name'],case,rows_by_case[case['name']],size,args.version,k,route)
                conditions.append(condition)
                for index,image in previews:
                    tile=Image.new('RGB',(640,222));tile.paste(image.resize((640,192),Image.Resampling.NEAREST).convert('RGB'),(0,30))
                    ImageDraw.Draw(tile).text((8,8),case['name']+' frame '+str(index)+' | {}x{} model pixels'.format(*size),fill=(0,255,0))
                    tiles.append(tile)
                print('[DAT]',condition['stimulus_id'],condition['bytes'],'bytes',flush=True)
            sheet=Image.new('RGB',(1920,222*len(conditions)))
            for i,tile in enumerate(tiles):sheet.paste(tile,((i%3)*640,(i//3)*222))
            sheet.save(bundle/'preview/inputs_contact_sheet.png')
            manifest=dict(schema='airsim-heading-stimulus-suite-v1',id=bid,source_capture=plan['source_capture'],
                 route_id=identity,nominal_speed_mps=route['speed_mps'],
                 frame_ms=104,frames_per_condition=100,width=size[0],height=size[1],intrinsics=k,conditions=conditions,
                 evaluation=dict(warmup_frames=20,stable_frames_inclusive=[20,99]),
                 preprocessing=plan['conversion'],scope='same-route controlled heading development/regression, not independent scene/KITTI validation')
            dump(bundle/'manifest.json',manifest)
            bundle_artifact.update(status='completed',stimulus_ids=[c['stimulus_id'] for c in conditions])
            dump(bundle/'artifact.json',bundle_artifact)
            dump(bundle/'verification.json',dict(native_roundtrip_all_frames=True,total_dat_frames=sum(c['frames'] for c in conditions),
                 files_sha256={p.relative_to(bundle).as_posix():file_sha256(p) for p in bundle.rglob('*') if p.is_file() and p.name!='verification.json'}))
            for c in conditions:
                append_index(ROOT/'input/registry.csv',dict(path=(bundle/c['dat']).relative_to(ROOT).as_posix(),
                     width=c['width'],height=c['height'],frames=c['frames'],channels=1,sha256=c['sha256'],scope='reusable'),'path')
            append_index(ROOT/'experiments/registry.csv',dict(id=bid,kind='stimulus_bundle',path=bundle.relative_to(ROOT).as_posix(),
                 status='completed',parent_run_ids=';'.join(bundle_artifact['parent_run_ids']),
                 stimulus_ids=';'.join(bundle_artifact['stimulus_ids']),notes=bundle_artifact['notes']),'id')
            results.append(dict(bundle=bundle.relative_to(ROOT).as_posix(),conditions=conditions,intrinsics=k))
        dump(audit/'summary.json',dict(bundles=results,dat_files=sum(len(b['conditions']) for b in results),model_run=False,
                                     source_checksum_file_sha256=file_sha256(source/'checksums.json')))
        artifact.update(status='completed',stimulus_ids=[c['stimulus_id'] for b in results for c in b['conditions']])
        dump(audit/'completion.json',dict(complete=True,model_accuracy_passed=None,local_flow_gt_certified=False))
    except Exception as e:
        code=1;artifact['status']='failed';dump(audit/'error.json',dict(type=type(e).__name__,message=str(e)))
        if 'bundle_artifact' in locals() and bundle_artifact['status']=='running':
            bundle_artifact['status']='failed';dump(bundle/'artifact.json',bundle_artifact)
        print('[ERROR]',e,'; new partial directories retained, no old data overwritten',file=sys.stderr)
    finally:
        dump(audit/'artifact.json',artifact)
        append_index(ROOT/'experiments/registry.csv',dict(id=audit.name,kind='validation',path=audit.relative_to(ROOT).as_posix(),
             status=artifact['status'],parent_run_ids=plan['source_capture_id'],stimulus_ids=';'.join(artifact['stimulus_ids']),notes=artifact['notes']),'id')
    print('[audit]',audit)
    return code


if __name__=='__main__':sys.exit(main())
