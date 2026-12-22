"""Export the complete existing first-round planar results, without model replay."""
from airsim_depth_common_v01 import *
import shutil

PARENT=ROOT/'experiments/validation/20261220_190649_974429__airsim_planar_160x48_f001128__numpy_cpu__r01'
METHODS=['full26','half26','full52','half52','full104','half104']
LABELS=['160×48 /26ms','80×24 /26ms','160×48 /52ms','80×24 /52ms','160×48 /104ms','80×24 /104ms']

def main():
    assert all(sha(PARENT/n)==h for n,h in load(PARENT/'checksums.json').items())
    s=load(PARENT/'summary.json')
    f=np.load(PARENT/'predictions.npz')
    out=ROOT/'outputs/comparisons/airsim'/(stamp()+'__planar_first_round_tables__v01')
    out.mkdir(parents=True,exist_ok=False)
    speed,turn=f['speed_kmh'],f['turn']
    table=[]
    for locked in (False,True):
        for key,label in zip(METHODS,LABELS):
            method=key+('_locked' if locked else '')
            dt=next(ms for ms in ('104','52','26') if key.endswith(ms))
            a,v=f[method+'_omega_deg_s'],f[method+'_vz_m_s']
            gy,gv=f['omega_gt_'+dt],f['vz_gt_'+dt]
            for sp in (1,5,10,20,30):
                moving=speed==sp
                mixed=moving&(turn!=0)
                straight=moving&(turn==0)
                record=dict(method=method,label=label,lateral_zero_assumption=locked,kmh=sp,n_velocity=int(moving.sum()),
                    n_yaw=int(mixed.sum()),n_translation=int(straight.sum()),real_vz_m_s=float(gv[moving].mean()),
                    estimated_vz_m_s=float(v[moving].mean()),vz_mae_m_s=float(abs(v[moving]-gv[moving]).mean()),
                    vz_p95_m_s=float(np.percentile(abs(v[moving]-gv[moving]),95)),
                    yaw_mae_deg_s=float(abs(a[mixed]-gy[mixed]).mean()),
                    yaw_p95_deg_s=float(np.percentile(abs(a[mixed]-gy[mixed]),95)),
                    yaw_sign_correct=int((a[mixed]*gy[mixed]>0).sum()),
                    false_yaw=int((abs(a[straight])>=.3).sum()))
                assert abs(record['vz_mae_m_s']-s[method][str(sp)]['vz']['mae'])<1e-10
                table.append(record)
    def csvwrite(name,rows):
        with (out/name).open('x',encoding='utf-8-sig',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
    csvwrite('by_speed_all_methods.csv',table)
    windows=[]
    for locked in (False,True):
        for key in METHODS:
            method=key+('_locked' if locked else '')
            dt=next(ms for ms in ('104','52','26') if key.endswith(ms))
            for i in range(len(speed)):
                windows.append(dict(method=method,case=str(f['case'][i]),center_m=float(f['center_m'][i]),
                    kmh=float(speed[i]),reference_yaw_deg_s=float(f['omega_gt_'+dt][i]),
                    predicted_yaw_deg_s=float(f[method+'_omega_deg_s'][i]),
                    reference_vz_m_s=float(f['vz_gt_'+dt][i]),predicted_vz_m_s=float(f[method+'_vz_m_s'][i]),
                    valid=bool(f[method+'_valid'][i])))
    csvwrite('discrete_every_window.csv',windows)
    seqrows=[]
    for key in ['seq_v1_ref','seq_v1_pi3','seq_v1_calibrated','seq_ideal_ref','seq_ideal_pi3','seq_ideal_calibrated']:
        for i in range(480):
            has_meters=key+'_vz_m_s' in f
            seqrows.append(dict(method=key,case=str(f['seq_case'][i]),response_frame=int(f['seq_response_frame'][i]),
                center_frame=int(f['seq_center_frame'][i]),calibration_window=80<=i<120,
                reference_yaw_deg_s=float(f['seq_omega_gt'][i]),predicted_yaw_deg_s=float(f[key+'_omega_deg_s'][i]),
                reference_vz_m_s=float(f['seq_vz_gt'][i]),
                predicted_vz_m_s=float(f[key+'_vz_m_s'][i]) if has_meters else '',
                forward_model_units_s=float(f[key+'_forward_units_s'][i]),valid=bool(f[key+'_valid'][i])))
    csvwrite('continuous_every_window.csv',seqrows)
    lines=['# 第一轮角速度与前进线速度完整数据表 V01','',
        '本文件直接读取已有归档，未重新训练、调权重或运行V1。全部速度单位与样本数写在表内。',
        '主方法为固定水平与垂直初始总比1∶10的联合求解，保留横移作为内部未知数。','',
        '## 1 先说明26、52、104 ms','',
        '正确数字是104，不是105。它们是相邻输入图像在实验中代表的运动时间间隔。',
        'AirSim暂停后按已知速度和这一时间间隔安排相机位置与朝向，再采集图像。不是电脑每隔这么多毫秒一定完成一次截图，也不是RPC或网络耗时。',
        '例如30 km/h约8.333 m/s，26、52、104 ms对应相邻图像前进约0.217、0.433、0.867米。',
        '每次使用9帧。26、52、104 ms分别覆盖208、416、832 ms，中心运动到输出可用分别相隔104、208、416 ms，不含计算时间。','',
        '## 2 我们做了哪两批实验','',
        '|批次|实际做法|用途|',
        '|---|---|---|',
        '|A，多速度短片|在同一道路12处，每处测0、1、5、10、20、30 km/h，各配0和±1°/秒偏航，取短窗口|看图像尺寸和采样间隔怎么影响估计|',
        '|B，连续片段|单独一批30 km/h连续行驶图像，每段100帧，104 ms|比较AirSim参考深度与π³mos深度|','',
        'A使用AirSim参考深度。B分别使用AirSim、π³mos原始相对深度、一次标定π³mos。两批不是同一段视频，因此同为30 km/h、104 ms也不应当作完全相同输入。',
        'A每个车速36个有平移窗口，其中12个只前进、24个前进同时转动。线速度误差看36个，旋转误差看24个，误报只看12个纯前进。',
        '例如A的0.241 m/s，是五档车速共180个有平移窗口的平均误差，不是30 km/h单独成绩。','',
        '## 3 批次A，每种车速的前进平均估计','',
        '单位米/秒。每格36个窗口。真实前进速度为约车速÷3.6。平均估计接近真值不保证每个窗口都准，所以下一表另列平均绝对误差。']
    def grid(title,field,fmt,real=False,locked=False):
        lines.extend(['',title,'','|车速 km/h|'+('真实前进 m/s|' if real else '')+'|'.join(LABELS)+'|',
                      '|---:|'+('---:|' if real else '')+'---:|'*6])
        for sp in (1,5,10,20,30):
            rr=[next(r for r in table if r['method']==key+('_locked' if locked else '') and r['kmh']==sp) for key in METHODS]
            cells=[str(sp)]+([f"{sp/3.6:.3f}"] if real else [])+[fmt(r[field]) for r in rr]
            lines.append('|'+'|'.join(cells)+'|')
    grid('### 3.1 前进平均估计','estimated_vz_m_s',lambda x:f'{x:.3f}',real=True)
    grid('### 3.2 前进速度平均绝对误差，米/秒','vz_mae_m_s',lambda x:f'{x:.3f}')
    grid('### 3.3 前进速度P95误差，米/秒','vz_p95_m_s',lambda x:f'{x:.3f}')
    lines.extend(['','## 4 批次A，旋转估计','',
        '真实旋转为±1°/秒。旋转MAE及P95只看每档24个混合窗口。误报看每档12个纯前进窗口，绝对估计≥0.3°/秒计一次。'])
    grid('### 4.1 旋转平均绝对误差，度/秒','yaw_mae_deg_s',lambda x:f'{x:.3f}')
    grid('### 4.2 旋转P95误差，度/秒','yaw_p95_deg_s',lambda x:f'{x:.3f}')
    grid('### 4.3 纯前进误报次数','false_yaw',lambda x:f'{x}/12')
    grid('### 4.4 旋转方向正确次数','yaw_sign_correct',lambda x:f'{x}/24')
    lines.extend(['','## 5 批次A，六配置汇总','',
        '线速度看180个有平移窗口，旋转看120个混合窗口，误报看60个纯前进窗口。P95不是置信区间。',
        '|配置|前进MAE m/s|前进P95|混合旋转MAE °/s|旋转P95|误报 /60|',
        '|---|---:|---:|---:|---:|---:|'])
    for key,label in zip(METHODS,LABELS):
        d=s[key]
        mask=(speed>0)&(turn!=0)
        dt=next(ms for ms in ('104','52','26') if key.endswith(ms))
        e=abs(f[key+'_omega_deg_s'][mask]-f['omega_gt_'+dt][mask])
        lines.append(f"|{label}|{d['moving']['vz']['mae']:.3f}|{d['moving']['vz']['p95']:.3f}|{e.mean():.3f}|{np.percentile(e,95):.3f}|{d['straight']['alarms']}/60|")
    lines.extend(['','## 6 静止和纯旋转控制','',
        '每配置12个静止、24个纯旋转窗口。纯旋转时真实前进为0，表中前进误差也就是不应出现的前进量。',
        '|配置|静止误报 /12|静止前进MAE m/s|纯旋转MAE °/s|纯旋转时前进MAE m/s|',
        '|---|---:|---:|---:|---:|'])
    for key,label in zip(METHODS,LABELS):
        d=s[key]
        lines.append(f"|{label}|{d['static']['alarms']}/12|{d['static']['vz']['mae']:.3f}|{d['pure_yaw']['omega']['mae']:.3f}|{d['pure_yaw']['vz']['mae']:.3f}|")
    lines.extend(['','## 7 批次B，固定30 km/h连续图像','',
        '下面只比较同一批160×48、104 ms数据。π³mos标定系数约12.089，只用纯前进前40窗口求得。',
        '纯前进评分只用后40窗口，混合两方向合计160窗口。纯前进真值约8.333 m/s，混合前向真值均值约8.284 m/s。',
        '混合时相机在转动，前向分量略小于世界平移速度大小。','',
        '|运动|深度|数量|真实前进均值 m/s|前进估计均值|前进MAE m/s|前进P95|旋转MAE °/s|旋转P95|纯前进误报|',
        '|---|---|---:|---:|---|---|---|---:|---:|---|'])
    for group,glabel in [('straight','只前进'),('mixed','前进同时旋转')]:
        for key,label in [('seq_v1_ref','AirSim参考'),('seq_v1_pi3','π³mos原始'),('seq_v1_calibrated','π³mos一次标定')]:
            d=s[key][group]
            v=d.get('vz')
            lines.append('|'+ '|'.join([glabel,label,str(d['n']),f"{s['seq_v1_ref'][group]['vz']['reference']:.3f}",
                f"{v['predicted']:.3f} m/s" if v else f"{d['forward_units_s_mean']:.3f} 模型单位/s",
                f"{v['mae']:.3f}" if v else '无米制误差',f"{v['p95']:.3f}" if v else '无米制误差',
                f"{d['omega']['mae']:.3f}",f"{d['omega']['p95']:.3f}",
                f"{d['alarms']}/{d['n']}" if group=='straight' else '不适用'])+'|')
    lines.extend(['','## 8 第一轮的额外方法对照','',
        '以下强制假设没有横向运动。数据几乎没有横移，因此可能获益，但不能据此用于斜行或侧滑。主表仍保留横移未知数。',
        '|配置|前进MAE m/s|混合旋转MAE °/s|旋转P95|纯前进误报 /60|','|---|---:|---:|---:|---:|'])
    for key,label in zip(METHODS,LABELS):
        k=key+'_locked'; d=s[k]; mask=(speed>0)&(turn!=0)
        dt=next(ms for ms in ('104','52','26') if key.endswith(ms))
        e=abs(f[k+'_omega_deg_s'][mask]-f['omega_gt_'+dt][mask])
        lines.append(f"|{label}|{d['moving']['vz']['mae']:.3f}|{e.mean():.3f}|{np.percentile(e,95):.3f}|{d['straight']['alarms']}/60|")
    grid('### 8.1 强制无横移，各车速前进MAE m/s','vz_mae_m_s',lambda x:f'{x:.3f}',locked=True)
    grid('### 8.2 强制无横移，各车速旋转MAE °/s','yaw_mae_deg_s',lambda x:f'{x:.3f}',locked=True)
    lines.extend(['','### 8.3 连续混合片段的理想运动对照','',
        '理想运动是诊断输入，实际运行拿不到。这里160个混合窗口与第7节对应。',
        '|局部运动|深度|旋转MAE °/s|前进MAE m/s|','|---|---|---:|---:|'])
    for key,label in [('seq_ideal_ref','AirSim参考'),('seq_ideal_calibrated','π³mos一次标定')]:
        d=s[key]['mixed']
        lines.append(f"|理想几何运动|{label}|{d['omega']['mae']:.9f}|{d['vz']['mae']:.9f}|")
    lines.extend(['','## 9 用直白的话解释结果','',
        '1. 26 ms不是所有情况下最好。较快平移时它更容易保留速度幅度；慢速时104 ms可能更准。',
        '2. 在这批数据中，前进速度总体较好的配置是160×48、26 ms，平均误差0.241 m/s。30 km/h单独误差为0.373 m/s。',
        '3. 偏航总体较好的配置是80×24、104 ms，混合平均误差0.291°/秒，但仍有15/60纯前进误报。',
        '4. 连续30 km/h的104 ms测试很差，两种深度都把约8.3 m/s估成约3.7～3.9 m/s。这不能抹掉短间隔结果，也不能拿短间隔成绩冒充连续片段已通过。',
        '5. π³mos原始深度没有米制，先借助AirSim标定才能列米/秒。没有26 ms下π³mos成绩，不能填表假定它与AirSim一样。',
        '6. 所有数据来自同一路段，只有0和±1°/秒。尚未完成独立道路、完整低速范围和连续动态验收。','',
        '## 10 全部数值文件','',
        '当前目录同时提供by_speed_all_methods.csv，包含两种求解假设、每车速的均值、MAE、P95、方向和误报。',
        'discrete_every_window.csv保存2592行离散逐窗结果。continuous_every_window.csv保存2880行连续逐窗结果，包含V1与理想运动、参考与原始及标定π³mos。标定窗口单列。',
        '原始来源为 '+PARENT.relative_to(ROOT).as_posix()+'。源归档哈希核对后才生成本报告。'])
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    shutil.copyfile(__file__,out/Path(__file__).name)
    register(out,'comparison',[PARENT.name],{p.relative_to(ROOT).as_posix():sha(p) for p in
        (PARENT/'summary.json',PARENT/'predictions.npz',PARENT/'checksums.json',Path(__file__))},
        'Complete first-round planar tables. Separate moving speed (36 per speed), mixed yaw (24), translation alarms (12). No model replay.')
    print(out,flush=True)
    print('by_speed',len(table),'discrete',len(windows),'continuous',len(seqrows),flush=True)

if __name__=='__main__':main()

