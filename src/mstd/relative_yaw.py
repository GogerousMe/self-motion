"""Explicit image-relative yaw intervals; no map heading or inference truth input."""
import math


def intervals(observations, *, window_frames, frame_ms):
    """Convert ordered endpoint observations. Sequence time is assigned cadence."""
    if not isinstance(window_frames,int) or window_frames<1 or not math.isfinite(frame_ms) or frame_ms<=0:
        raise ValueError('Positive window length and explicit finite cadence required')
    duration=window_frames*frame_ms/1000
    result=[]
    for i,row in enumerate(observations):
        if row['frame']!=i:raise ValueError('Consecutive endpoint frames required')
        complete=i>=window_frames
        if row['valid'] and not complete:raise ValueError('Valid estimate before complete image window')
        if row.get('duration_s') is not None and not math.isclose(row['duration_s'],duration,abs_tol=1e-12):raise ValueError('Observation duration differs from declared cadence')
        valid=bool(row['valid']) and complete
        delta=rate=None
        if valid:
            delta=float(row['yaw_delta_deg']);rate=float(row['yaw_rate_deg_s'])
            if not math.isfinite(delta) or not math.isfinite(rate) or not math.isclose(delta,rate*duration,abs_tol=1e-9):raise ValueError('Finite consistent angle/rate required')
        start=i-window_frames if complete else None
        result.append(dict(schema='mstd-relative-yaw-interval-v1',endpoint_frame=i,
                           start_frame=start,end_frame=i if complete else None,
                           sequence_start_s=None if start is None else start*frame_ms/1000,
                           sequence_end_s=None if start is None else i*frame_ms/1000,
                           duration_s=duration if complete else None,valid=valid,
                           yaw_delta_deg=delta,yaw_rate_deg_s=rate,
                           reason=None if valid else row.get('reason','unavailable'),
                           available_after_frame=i,processing_latency_s=None,
                           time_basis='assigned_sequence_cadence_not_RPC_elapsed',
                           positive_yaw='camera_rightward_turn',method=row.get('method','unavailable'),
                           reference='relative_camera_yaw_over_interval_not_world_heading'))
    return result


def nonoverlapping(rows, *, window_frames):
    """Select fixed blocks anchored at frame zero; retain invalid blocks and tail."""
    if not isinstance(window_frames,int) or window_frames<1:raise ValueError('Positive window required')
    if any(r['endpoint_frame']!=i for i,r in enumerate(rows)):raise ValueError('Consecutive interval rows required')
    selected=[]
    for end in range(window_frames,len(rows),window_frames):
        r=rows[end]
        if r['start_frame']!=end-window_frames or r['end_frame']!=end:raise ValueError('Interval endpoint mismatch')
        selected.append(dict(r))
    last=selected[-1]['end_frame'] if selected else 0
    tail=None if len(rows)<=1 or last==len(rows)-1 else dict(start_frame=last,end_frame=len(rows)-1,reason='incomplete_fixed_window_not_estimated')
    return dict(schema='mstd-relative-yaw-blocks-v1',anchor_frame=0,blocks=selected,
                unestimated_tail=tail,overlapping_windows_summed=False)


def compose_segments(blocks):
    """Yaw-only sums in each contiguous valid segment; never bridge a missing block."""
    segments=[];active=None;previous_end=None
    for row in blocks:
        if previous_end is not None and row['start_frame']!=previous_end:raise ValueError('Nonadjacent/overlapping blocks')
        previous_end=row['end_frame']
        if not row['valid']:
            active=None
            continue
        if active is None:
            active=dict(start_frame=row['start_frame'],end_frame=row['end_frame'],yaw_delta_deg=0.,blocks=0)
            segments.append(active)
        active['end_frame']=row['end_frame'];active['yaw_delta_deg']+=row['yaw_delta_deg'];active['blocks']+=1
    return segments
