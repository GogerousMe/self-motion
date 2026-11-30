"""Passive layer monitors: sampling only affects saved data, never model updates."""
import csv
import json
from pathlib import Path

import numpy as np

from .v1_recording import RawWriter,dump_json
from .heading_feedback import TICK_FIELDS, TICK_UNITS


class ArrayMonitor:
    def __init__(self,path,shape,layout,units,extra=None):
        self.path=Path(path)
        self.path.mkdir(parents=True,exist_ok=False)
        self.shape=tuple(shape)
        self.layout,self.units=layout,units
        self.extra=extra or {}
        self.stream=(self.path/'values.f32').open('xb')
        self.indices,self.times=[],[]

    def append(self,value,index,timestamp_s):
        value=np.asarray(value)
        if value.shape!=self.shape or not np.isfinite(value).all():
            raise ValueError('invalid monitor array')
        self.stream.write(value.astype('<f4',copy=False).tobytes())
        self.indices.append(index);self.times.append(timestamp_s)

    def close(self,success):
        self.stream.close()
        if success:
            dump_json(self.path/'metadata.json',{
                'schema':'mstd-layer-monitor-v1','complete':True,'file':'values.f32',
                'dtype':'float32-le','layout':'T'+self.layout,'units':self.units,
                'shape':[len(self.indices),*self.shape],
                'sample_indices':self.indices,'timestamps_s':self.times,**self.extra})

    def append_batch(self, values, indices, timestamps_s):
        values = np.asarray(values)
        if (values.shape != (len(indices), *self.shape) or len(indices) != len(timestamps_s)
                or not np.isfinite(values).all()):
            raise ValueError('invalid monitor batch')
        self.stream.write(values.astype('<f4', copy=False).tobytes())
        self.indices.extend(indices)
        self.times.extend(timestamps_s)


class ModelMonitors:
    def __init__(self,output,model,provenance):
        self.output,self.model=Path(output),model
        self.config=model.config['monitors']
        self.stride=self.config['every_n_frames']
        self.arrays={}
        self.feedback_ticks = None
        self.raw=None
        self.raw_indices=[]
        self.raw_times=[]
        self.summary_stream,self.estimates_stream=None,None
        self.spike_streams={}
        self.spike_records={}
        self.spiking=model.config['mt_backend']=='python_spiking'
        self.raw_provenance={**provenance,'monitor_every_n_frames':self.stride}
        root=self.output/'monitors'
        directions=list(model.projection.directions_rad) if model.projection else None
        if self.config['v1']:
            self.raw=RawWriter(root/'v1',model.width,model.height,model.interval*self.stride,self.raw_provenance)
        for name,key,units in (('mt_projection','direction_rates','Hz'),('mt_pooling','pooled_rates','Hz'),
                               ('mt_normalization','activity','dimensionless')):
            if self.config[name] and model.mt:
                target=({'mt_projection':'mt_exc_rates','mt_pooling':'mt_filtered_rates','mt_normalization':'mt_readout_activity'}[name]
                        if self.spiking else name)
                extra={'directions_rad':directions,'coordinates':'x-right_y-down'}
                if model.config['mt_backend']=='learned_continuous':
                    units='dimensionless'
                    extra.update(semantic='eight-channel synthesis of frozen gated direction evidence; not Hz; projection/pooling aliases of activity',
                                 direction_mode=model.config['mt_direction_readout']['mode'],
                                 synthesis='sum(activity * direction_unit) equals the exact MT vector field',
                                 timestamp_reference='frame_start; available at frame end',
                                 v1_center_delay_frames=4)
                if self.spiking:extra.update(timestamp_reference='frame_end',semantic={
                    'direction_rates':'observed MT excitatory spike count / frame duration',
                    'pooled_rates':'causal exponential rate trace; no spatial pooling',
                    'activity':'rate readout adapter; not neural divisive normalization'}[key])
                if self.spiking and key == 'activity' and model.config['mt_readout_radius']:
                    extra.update(spatial_readout_radius=model.config['mt_readout_radius'],
                                 semantic='boundary-normalized spatial mean of normalized MT rate traces, supplied to MSTd each tick')
                monitor=ArrayMonitor(root/target,(8,model.height,model.width),'DYX',units,extra)
                self.arrays[target]=(monitor,key)
        if model.config['mt_backend']=='learned_continuous' and self.config['mt_normalization']:
            self.arrays['mt_vectors']=(ArrayMonitor(
                root/'mt_vectors',(2,model.height,model.width),'CYX','dimensionless',
                dict(component_names=['image_x_right','image_y_down'],timestamp_reference='frame_start; available at frame end',
                     v1_center_delay_frames=4,semantic=('corrected MT before reliability weighting' if model.heading_weighting else 'exact vector field supplied to MSTd; not dense velocity'))), 'vectors')
        if (getattr(model.mt,'rescue',None) or (hasattr(model.mt,'config') and getattr(model.mt.config,'motion_gate_enabled',True) is False)) and self.config['mt_motion_rescue']:
            for name,shape,layout,units,key in (
                ('mt_legacy_vectors',(2,model.height,model.width),'CYX','dimensionless original MT before additive rescue','legacy_vectors'),
                ('mt_rescue_added',(model.height,model.width),'YX','binary newly admitted locations','rescue_added'),
                ('mt_rescue_probability',(model.height,model.width),'YX','local motion probability, not direction reliability','rescue_probability')):
                self.arrays[name]=(ArrayMonitor(root/name,shape,layout,units,dict(policy='additive rescue' if getattr(model.mt,'rescue',None) else 'hard gate disabled; rescue-named monitors describe legacy mask difference',image_center_delay_frames=4)),key)
        if model.heading_weighting and self.config['heading_weighting']:
            for name,shape,layout,units,key in (
                ('heading_weighting_confidence',(model.height,model.width),'YX','legacy direction reliability probability','confidence'),
                ('heading_weighting_vectors',(2,model.height,model.width),'CYX','dimensionless weighted heading votes','vectors')):
                self.arrays[name]=(ArrayMonitor(root/name,shape,layout,units,
                    dict(timestamp_reference='frame_start; available at frame end',image_delay_frames=4,
                         confidence_calibrated_for='legacy linear direction, transferred to corrected MT')),key)
        if self.spiking and self.config['mt_normalization'] and model.config['mt_readout_radius']:
            self.arrays['mt_unpooled_readout_activity'] = (ArrayMonitor(
                root/'mt_unpooled_readout_activity',(8,model.height,model.width),'DYX','dimensionless',
                dict(directions_rad=directions,timestamp_reference='frame_end',
                     semantic='normalized MT rate traces before spatial readout averaging')), 'unpooled_activity')
        if self.spiking:
            if self.config['mt_projection']:
                self.arrays['mt_inh_rates']=(ArrayMonitor(root/'mt_inh_rates',(8,model.height,model.width),'DYX','Hz',
                     {'timestamp_reference':'frame_end','directions_rad':directions}),'inh_rates')
                if model.mt.competition:
                    self.arrays['mt_competition_rates'] = (ArrayMonitor(
                        root/'mt_competition_rates', (8,model.height,model.width), 'DYX', 'Hz',
                        {'timestamp_reference':'frame_end', 'directions_rad':directions,
                         'semantic':'observed competition J spike count / frame duration'}), 'competition_rates')
            if self.config['neural_state']:
                for key,units in (('exc_voltage','mV'),('inh_voltage','mV'),('exc_recovery','model units'),
                                  ('inh_recovery','model units'),('exc_conductance','effective conductance'),('inh_conductance','effective conductance')):
                    name='mt_'+key
                    self.arrays[name]=(ArrayMonitor(root/name,(8,model.height,model.width),'DYX',units,
                                                  {'timestamp_reference':'frame_end'}),key)
                if model.config['mt_spatial']['enabled']:
                    key = 'spatial_exc_conductance'
                    self.arrays['mt_' + key] = (ArrayMonitor(
                        root / ('mt_' + key), (8, model.height, model.width), 'DYX',
                        'effective conductance', {'timestamp_reference': 'frame_end',
                        'semantic': 'delayed same-direction spatial excitation onto MT-E',
                        'mt_spatial': model.config['mt_spatial']}), key)
                if model.mt.competition:
                    for key, units, semantic in (
                            ('competition_voltage', 'mV', 'competition J membrane voltage'),
                            ('competition_recovery', 'model units', 'competition J recovery variable'),
                            ('competition_exc_conductance', 'effective conductance', 'E to J excitation'),
                            ('competition_inh_conductance', 'effective conductance', 'J to MT-E cross-direction inhibition')):
                        self.arrays['mt_'+key] = (ArrayMonitor(
                            root/('mt_'+key), (8,model.height,model.width), 'DYX', units,
                            {'timestamp_reference':'frame_end', 'semantic':semantic,
                             'mt_competition':model.config['mt_competition']}), key)
            if self.config['spikes']:
                event_root=root/'spikes';event_root.mkdir(parents=True,exist_ok=False)
                groups = ['v1', 'exc', 'inh']
                if model.mt.competition:
                    groups.append('competition')
                for group in groups:
                    self.spike_streams[group]=(event_root/f'{group}.events').open('xb')
                    self.spike_records[group]=0
        if self.config.get('heading_feedback') and model.heading_feedback:
            extra = {'timestamp_reference':'tick_end', 'directions_rad':directions,
                     'coordinates':'x-right_y-down', 'heading_feedback':model.config['heading_feedback']}
            for key, units in (('support','dimensionless'), ('generated','effective conductance increment'),
                               ('arrived','effective conductance increment'), ('conductance','effective conductance')):
                name = 'heading_feedback_' + key
                self.arrays[name] = (ArrayMonitor(root/name, (8,model.height,model.width), 'DYX', units, extra), key)
            self.arrays['heading_feedback_weights'] = (ArrayMonitor(
                root/'heading_feedback_weights', (len(model.centers),), 'K', 'dimensionless',
                {'centers_px':[list(c) for c in model.centers], 'timestamp_reference':'tick_end'}), 'weights')
            self.feedback_ticks = ArrayMonitor(root/'heading_feedback_ticks', (len(TICK_FIELDS),), 'F', 'mixed',
                {'fields':list(TICK_FIELDS), 'field_units':list(TICK_UNITS),
                 'dt_ms':model.config['spiking']['dt_ms'], 'timestamp_reference':'tick_end',
                 'note':'all neural ticks, independent of frame monitor stride; arrived/conductance include external callback events'})
        if self.config['mstd'] and model.mstd:
            extra={'centers_px':[list(c) for c in model.centers],
                   'bearing_calibrated':model.intrinsics is not None}
            self.arrays['mstd_activity']=(ArrayMonitor(root/'mstd_activity',(len(model.centers),),'K','dimensionless',extra),'activity')
            self.arrays['mstd_scores']=(ArrayMonitor(root/'mstd_scores',(len(model.centers),),'K','dimensionless',extra),'template_scores')
            self.estimates_stream=(self.output/'estimates.jsonl').open('x',encoding='utf-8')
        if self.config['summary']:
            self.summary_stream=(self.output/'frames.csv').open('x',newline='',encoding='utf-8')
            self.summary_writer=csv.DictWriter(self.summary_stream,fieldnames=[
                'frame','timestamp_s','available_timestamp_s','compute_s','v1_mean_hz','mt_evidence',
                'mstd_winner','mstd_margin','bearing_valid','alpha_x_deg','alpha_y_deg'])
            self.summary_writer.writeheader()

    def record(self,state,index,compute_s):
        if self.feedback_ticks:
            feedback = state['heading_feedback']
            times = feedback['timestamps_s']
            first = feedback['first_tick']
            self.feedback_ticks.append_batch(self.model.ops.host(feedback['ticks']),
                                             list(range(first, first+len(times))), times)
        if index%self.stride:return
        op=self.model.ops
        time=state['timestamp_s']
        if self.raw:
            self.raw.append(op.host(state['v1']))
            self.raw_indices.append(index);self.raw_times.append(time)
        for name,(monitor,key) in self.arrays.items():
            if name.startswith('heading_weighting_'):
                value=op.host(state['heading_weighting'][key])
            elif name.startswith('heading_feedback_'):
                value=op.host(state['heading_feedback'][key])
            elif name.startswith('mt_'):
                value=op.host(state['mt'][key])
            else:
                value=np.asarray(state['mstd'][key])
            monitor.append(value,index,state['available_timestamp_s'] if self.spiking else time)
        mst=state['mstd']
        if self.estimates_stream:
            self.estimates_stream.write(json.dumps({**mst,'frame':index,'input_timestamp_s':time,
                'estimate_timestamp_s':state['available_timestamp_s']},allow_nan=False)+'\n')
        if self.summary_stream:
            mean=float(state['v1'].mean())
            self.summary_writer.writerow({'frame':index,'timestamp_s':time,
                'available_timestamp_s':state['available_timestamp_s'],'compute_s':compute_s,
                'v1_mean_hz':mean,'mt_evidence':state['mt']['evidence'] if state['mt'] else None,
                'mstd_winner':mst['winner_index'] if mst else None,'mstd_margin':mst['margin'] if mst else None,
                'bearing_valid':mst['bearing_valid'] if mst else False,
                'alpha_x_deg':mst['alpha_x_deg'] if mst else None,'alpha_y_deg':mst['alpha_y_deg'] if mst else None})

    def record_spikes(self,tick,timestamp_s,events):
        """Passive sparse count events. Not CARLsim DAT; one record per nonzero bin/neuron."""
        dtype=np.dtype([('tick','<u8'),('neuron','<u4'),('count','<u4')])
        for group,stream in self.spike_streams.items():
            counts=self.model.ops.host(events[group]).reshape(-1)
            ids=np.flatnonzero(counts)
            if len(counts)>2**32 or (counts[ids]>np.iinfo(np.uint32).max).any():raise ValueError('spike event exceeds uint32 range')
            rows=np.empty(len(ids),dtype=dtype)
            rows['tick']=tick;rows['neuron']=ids;rows['count']=counts[ids]
            stream.write(rows.tobytes());self.spike_records[group]+=len(ids)

    def close(self,success):
        try:
            if self.raw:
                self.raw.close(success)
                if success and self.raw_indices:
                    path=self.raw.path/'metadata.json'
                    meta=json.loads(path.read_text(encoding='utf-8'))
                    meta.update({'sample_indices':self.raw_indices,'timestamps_s':self.raw_times,
                                 'monitor_every_n_frames':self.stride})
                    dump_json(path,meta)
            for monitor,_ in self.arrays.values():monitor.close(success)
            if self.feedback_ticks:self.feedback_ticks.close(success)
        finally:
            for stream in self.spike_streams.values():stream.close()
            if success and self.spike_streams:
                dump_json(self.output/'monitors/spikes/metadata.json',dict(
                    schema='mstd-python-spike-count-events-v1',complete=True,record_bytes=16,
                    fields=['tick:uint64-le','neuron:uint32-le','count:uint32-le'],
                    dt_ms=self.model.config['spiking']['dt_ms'],ticks=self.model.ticks,
                    timestamp_reference='(tick+1)*dt_ms, tick end; sequence starts at 0',
                    records=self.spike_records,files={g:g+'.events' for g in self.spike_streams},
                    shapes={'v1':[3,28,self.model.height,self.model.width],
                            'exc':[8,self.model.height,self.model.width],'inh':[8,self.model.height,self.model.width],
                            **({'competition':[8,self.model.height,self.model.width]} if self.model.mt.competition else {})},
                    note='all ticks recorded regardless of frame monitor stride; multi-events retain count'))
            if self.summary_stream:self.summary_stream.close()
            if self.estimates_stream:self.estimates_stream.close()

    def description(self):
        active={'v1':self.raw is not None,'summary':self.summary_stream is not None,
                'mstd':'mstd_activity' in self.arrays}
        active.update({name:({'mt_projection':'mt_exc_rates','mt_pooling':'mt_filtered_rates','mt_normalization':'mt_readout_activity'}[name]
                            if self.spiking else name) in self.arrays for name in ('mt_projection','mt_pooling','mt_normalization')})
        active.update(spikes=bool(self.spike_streams),neural_state='mt_exc_voltage' in self.arrays,
                      heading_feedback=self.feedback_ticks is not None,
                      heading_weighting='heading_weighting_confidence' in self.arrays)
        return {'requested':self.config,'active':active,'saved_arrays':list(self.arrays),
            'every_n_frames':self.stride,
            'note':'unrecorded frames are still processed; disabled layer monitors are inactive'}
