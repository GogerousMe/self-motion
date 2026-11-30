"""Actual sampled pose/view audit: heading is not within-clip yaw rotation."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import sys,math,shutil
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from run_airsim_baseline import load,read_rows
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json
from validate_airsim_capture import rotation
from run_mt_spatial_controls import register_run

def main():
    capture=ROOT/'experiments/validation/20261126_175921_487483__airsimnh_road090_capture__airsim_rpc__r01';plan=load(capture/'plan.json');road=plan['route']['road_yaw_deg'];direction=np.array([np.cos(np.deg2rad(road)),np.sin(np.deg2rad(road)),0]);base=read_rows(capture/'heading_p000/frames.jsonl');cases=[];frames=[0,50];sheet=Image.new('RGB',(1280,5*224+64));draw=ImageDraw.Draw(sheet)
    try:font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',19)
    except OSError:font=ImageFont.load_default()
    for j,name in enumerate(['heading_m015','heading_m007','heading_p000','heading_p007','heading_p015']):
        rows=read_rows(capture/name/'frames.jsonl');truth=load(capture/name/'heading_truth.json')['rows'];angles=[];yaw=[];same_path=[]
        for a,b in zip(rows,base):
            r=rotation(a['scene_pose']['orientation_xyzw']);local=r.T@direction;angles.append(math.degrees(math.atan2(local[1],local[0])));yaw.append(math.degrees(math.atan2(r[1,0],r[0,0])));same_path.append(float(np.linalg.norm(np.array(a['scene_pose']['position_ned_m'])-b['scene_pose']['position_ned_m'])))
        item=dict(case=name,measured_camera_yaw_deg=float(np.mean(yaw)),yaw_min=min(yaw),yaw_max=max(yaw),measured_translation_heading_deg=float(np.mean(angles)),max_adjacent_rotation_deg=max(t['rotation_step_deg'] for t in truth),same_world_path_max_position_delta_m=max(same_path),frame0_png_sha256=file_sha256(capture/name/rows[0]['scene_path']));cases.append(item)
        for col,frame in enumerate(frames):
            image=Image.open(capture/name/rows[frame]['scene_path']).convert('RGB');d=ImageDraw.Draw(image);cx=319.5;cy=95.5;fx=368.1178665161133;alpha=angles[frame];foe=cx+fx*math.tan(math.radians(alpha));d.line([(cx,0),(cx,191)],fill=(0,240,250),width=2);d.ellipse([foe-5,cy-5,foe+5,cy+5],outline=(255,220,0),width=3)
            x,y=col*640,j*224;sheet.paste(image,(x,y+32));draw.text((x+6,y+4),f'frame{frame} | heading{alpha:+.1f} deg | camera yaw{yaw[frame]:.1f} deg',font=font,fill=(240,240,240))
    draw.text((8,5*224+5),'Same frame = same world position. Cyan: optical center; gold: translation FOE from actual pose.',font=font,fill=(230,230,230));draw.text((8,5*224+33),'Each camera orientation stays fixed through its clip. These are NOT left/right-turn sequences.',font=font,fill=(230,230,230))
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/airsim'/f'{stamp}__road090_heading_pose_views__v01';out.mkdir(parents=True,exist_ok=False);sheet.save(out/'same_position_views.png');dump_json(out/'actual_pose_audit.json',cases);shutil.copy2(__file__,out/'audit_snapshot.py')
    lines=['# 实际相机视角与平移航向核对','',
      '真实采样位姿显示相机视角确实不同，但每段内相机朝向固定。所有条件沿同一世界90°轨迹运动，平移航向=世界运动方向−相机光轴朝向。这里±7/15°不是段内偏航旋转角速度，也不是车辆左转/右转。',
      '按同一帧号比较同一世界位置；实际位姿的投影/四元数与源PNG均保留，不靠文件名证明角度。图中金点是用实际位姿计算的平移FOE，不是对图像内容自动检测的点。','',
      '| 条件 | 实际相机世界yaw | 相机坐标平移航向 | 段内最大相邻旋转 | 共用世界路径最大位置差 |','|---|---:|---:|---:|---:|']
    for c in cases:lines.append(f'| {c["case"]} | {c["measured_camera_yaw_deg"]:.6f}° | {c["measured_translation_heading_deg"]:+.6f}° | {c["max_adjacent_rotation_deg"]:.6f}° | {c["same_world_path_max_position_delta_m"]:.3g}m |')
    lines+=['','320px图像中7°约对应FOE水平偏移22.6px，15°约49.3px。分段单独播放时不一定容易察觉固定视向差；不会看到相机逐渐左转或右转。','', '![同位置视角](same_position_views.png)'];(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[capture.name],stimulus_ids=[],input_paths=[capture.relative_to(ROOT).as_posix()],input_sha256=file_sha256(capture/'plan.json'),notes='Actual quaternion poses and same-position PNG heading audit; fixed view offsets, not yaw-rate/turning validation.'));print('OUTPUT',out,cases,flush=True)
if __name__=='__main__':main()
