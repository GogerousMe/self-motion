"""One stateful image -> V1 -> MT -> MSTd model; recording is separate."""
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
import json
from math import isfinite
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .data import V1Spec
from .mstd import horizontal_centers, DynamicsConfig
from .projection import load_projection
from .tensor_pipeline import DirectionMT,TensorMSTd
from .v1 import ArrayOps,MotionEnergyV1
from .neural import SpikeConfig,DelayLine,finite
from .spiking_mt import PythonSpikingMT
from .mt_circuit import SpatialConfig, CompetitionConfig, COMPETITION_NEURON_PARAMETERS
from .execution import execution_settings
from .validity import ValidityConfig
from .readout import ReadoutConfig
from .heading_feedback import HeadingFeedbackConfig, HeadingFeedback
from .learned_mt import LearnedMTConfig
from .heading_weighting import HeadingWeightingConfig, ReliabilityHeadingWeighting

DEFAULT_CONFIG = {
    'schema':'mstd-model-v1',
    'input':{'kind':'stimulus_dat','path':''},
    'output':'experiments/scratch/manual__model__r01',
    'backend':'numpy','device':'cpu','frame_ms':50,'max_frames':None,
    'projection_config':'configs/v1_projection.json','projection':'motionProj1',
    'intrinsics':None,'mt_radius':1,'mt_readout_radius':0,'mstd_template_count':9,
    'mt_backend':'rate',
    'mt_direction_readout':asdict(LearnedMTConfig()),
    'heading_weighting':asdict(HeadingWeightingConfig()),
    'mstd_validity':asdict(ValidityConfig()),
    'mstd_readout':asdict(ReadoutConfig()),
    'mstd_dynamics':asdict(DynamicsConfig()),
    'spiking':SpikeConfig().description(),
    'mt_spatial':SpatialConfig().description(),
    'mt_competition':CompetitionConfig().description(),
    'heading_feedback':HeadingFeedbackConfig().description(),
    'carlsim':{'executable':'','mode':'cpu','seed':42,'v1_rate_scale':1.0,'inhibition_enabled':True,'callback_layout':'legacy_mapped'},
    'layers':{'v1':True,'mt':True,'mstd':True},
    'monitors':{'v1':True,'mt_projection':True,'mt_pooling':True,
                'mt_normalization':True,'mstd':True,'summary':True,'every_n_frames':1,
                'spikes':False,'neural_state':False,'heading_feedback':False,'heading_weighting':False,'mt_motion_rescue':False},
    'progress_every':20,
}


def model_config(value=None):
    """Merge explicit settings into defaults and reject dependency mistakes."""
    config=deepcopy(DEFAULT_CONFIG)
    value=value or {}
    unknown=set(value)-set(config)
    if unknown:raise ValueError(f'unknown model settings: {sorted(unknown)}')
    for key,item in value.items():
        if key in ('input','layers','monitors','carlsim','spiking','mt_spatial','mt_competition','heading_feedback','heading_weighting','mstd_validity','mstd_readout','mstd_dynamics','mt_direction_readout'):
            if not isinstance(item,dict) or set(item)-set(config[key]):
                raise ValueError(f'invalid {key} settings')
            config[key].update(item)
        else:config[key]=item
    if config['mt_backend']=='python_spiking':
        config.update(execution_settings(value.get('backend'),value.get('device')))
    if config['schema']!='mstd-model-v1':raise ValueError('unsupported model configuration')
    ValidityConfig(**config['mstd_validity'])
    ReadoutConfig(**config['mstd_readout'])
    DynamicsConfig(**config['mstd_dynamics'])
    weighting=HeadingWeightingConfig(**config['heading_weighting'])
    if weighting.enabled:
        if (config['mt_backend']!='learned_continuous' or not config['layers']['mstd']
                or config['mt_direction_readout']['mode']!='constraint_residual'):
            raise ValueError('heading weighting requires corrected continuous MT and MSTd')
        if config['mstd_validity']['mode']!='geometry_support':raise ValueError('weighting requires original geometry_support validity')
    feedback = HeadingFeedbackConfig(**config['heading_feedback'])
    if feedback.enabled:
        if config['mt_backend'] != 'python_spiking' or not config['layers']['mt'] or not config['layers']['mstd']:
            raise ValueError('heading feedback requires Python spiking MT and MSTd enabled')
        if config['mstd_validity']['mode'] != 'geometry_support':
            raise ValueError('heading feedback requires geometry_support validity')
    spatial = SpatialConfig(**config['mt_spatial'])
    if spatial.enabled and config['mt_backend'] != 'python_spiking':
        raise ValueError('mt_spatial requires python_spiking backend')
    competition = CompetitionConfig(**config['mt_competition'])
    if competition.enabled and config['mt_backend'] != 'python_spiking':
        raise ValueError('mt_competition requires python_spiking backend')
    if config['mt_backend'] not in ('rate','carlsim','python_spiking','learned_continuous'):raise ValueError('unsupported MT backend')
    learned = LearnedMTConfig(**config['mt_direction_readout'])
    if learned.rescue_enabled and (config['mt_backend']!='learned_continuous' or learned.mode!='constraint_residual'):
        raise ValueError('motion rescue requires corrected continuous MT')
    if config['mt_backend']=='learned_continuous':
        if not config['layers']['mt'] or config['mt_radius'] != 0:
            raise ValueError('learned continuous MT requires MT enabled and mt_radius=0')
        if not all((learned.model_path, learned.model_sha256, learned.gate_path, learned.gate_sha256)):
            raise ValueError('learned continuous MT requires frozen model and gate paths/hashes')
    if config['mt_backend']=='python_spiking':
        neural=SpikeConfig(**config['spiking'])
        ticks=config['frame_ms']/neural.dt_ms
        if not isfinite(ticks) or abs(ticks-round(ticks))>1e-8 or ticks<1:
            raise ValueError('frame_ms must be an integer multiple of spiking.dt_ms')
        if config['mt_radius']!=0 or not config['layers']['mt']:
            raise ValueError('Python spiking MT requires mt_radius=0 and MT enabled')
    elif config['monitors']['spikes'] or config['monitors']['neural_state']:
        raise ValueError('neural monitors require python_spiking backend')
    if config['mt_backend']=='carlsim':
        native=config['carlsim']
        if not config['layers']['mt'] or config['mt_radius']!=0:
            raise ValueError('CARLsim baseline requires MT enabled and mt_radius=0')
        if native['mode'] not in ('cpu','gpu') or type(native['seed']) is not int or not 0<=native['seed']<2**31:
            raise ValueError('invalid CARLsim mode/seed')
        scale=native['v1_rate_scale']
        if isinstance(scale,bool) or not isinstance(scale,(int,float)) or not isfinite(scale) or scale<=0:
            raise ValueError('positive finite v1_rate_scale required')
        if not isinstance(native['executable'],str):raise ValueError('executable must be a path string')
        if type(native['inhibition_enabled']) is not bool:raise ValueError('inhibition_enabled must be boolean')
        if native['callback_layout'] not in ('legacy_mapped','standard'):raise ValueError('invalid callback_layout')
        if type(config['frame_ms']) is not int or config['frame_ms']<=0:
            raise ValueError('CARLsim requires positive integer frame_ms')
    for key in ('layers','monitors'):
        for name,item in config[key].items():
            if name!='every_n_frames' and type(item) is not bool:
                raise ValueError(f'{key}.{name} must be true or false')
    stride=config['monitors']['every_n_frames']
    if type(stride) is not int or stride<=0:raise ValueError('positive integer monitor stride required')
    if not any(config['layers'].values()):raise ValueError('enable at least one processing layer')
    if config['layers']['mstd'] and not config['layers']['mt']:
        raise ValueError('MSTd requires MT; disable MSTd when MT is disabled')
    kind=config['input']['kind']
    if kind not in ('stimulus_dat','v1_recording'):raise ValueError('unsupported input kind')
    if kind=='stimulus_dat' and not config['layers']['v1']:
        raise ValueError('image input requires V1; to disable V1 supply input.kind=v1_recording')
    if kind=='v1_recording' and config['layers']['v1']:
        raise ValueError('existing V1 rates require layers.v1=false; do not filter rates as images')
    dt=config['frame_ms']
    if isinstance(dt,bool) or not isinstance(dt,(int,float)) or not isfinite(dt) or dt<=0:
        raise ValueError('positive finite frame_ms required')
    for key in ('mt_radius','mt_readout_radius','progress_every'):
        if type(config[key]) is not int or config[key]<0:raise ValueError(f'invalid {key}')
    if config['mt_readout_radius'] and config['mt_backend'] != 'python_spiking':
        raise ValueError('MT spatial readout requires the Python spiking backend')
    if type(config['mstd_template_count']) is not int or config['mstd_template_count']<2:
        raise ValueError('at least two MSTd templates required')
    if config['max_frames'] is not None and (type(config['max_frames']) is not int or config['max_frames']<=0):
        raise ValueError('positive max_frames required')
    return config


def load_model_config(path):
    return model_config(json.loads(Path(path).read_text(encoding='utf-8')))


class VisionModel:
    """V1 and MSTd use the selected array device.

    Learned continuous MT explicitly computes on CPU and transfers its fields;
    the spiking and legacy rate branches use the selected array device.

    Layer switches control computation. Monitor switches belong to the runner
    and do not change this model's state or outputs.
    """
    def __init__(self,width,height,config=None):
        self.config=model_config(config)
        if self.config['mt_backend']=='carlsim':
            raise ValueError('CARLsim is an offline backend; use simulate(), not VisionModel.step()')
        self.width,self.height=width,height
        self.interval=self.config['frame_ms']/1000
        layers=self.config['layers']
        self.v1=MotionEnergyV1(width,height,self.interval,self.config['backend'],self.config['device']) if layers['v1'] else None
        self.ops=self.v1.ops if self.v1 else ArrayOps(self.config['backend'],self.config['device'])
        self.mt,self.mstd,self.projection=None,None,None
        self.intrinsics=self.config['intrinsics']
        self.centers=()
        if layers['mt']:
            if self.config['mt_backend']=='learned_continuous':
                from .learned_mt import LearnedDirectionMT
                from .learned_readout import DIRECTIONS
                self.projection=SimpleNamespace(directions_rad=tuple(DIRECTIONS))
                self.mt=LearnedDirectionMT(self.ops,width,height,self.config['frame_ms'],
                                           LearnedMTConfig(**self.config['mt_direction_readout']))
            else:
                self.projection=load_projection(self.config['projection_config'],self.config['projection'])
                self.mt=(PythonSpikingMT(self.ops,self.projection,width,height,SpikeConfig(**self.config['spiking']),
                                     spatial_config=SpatialConfig(**self.config['mt_spatial']),
                                     competition_config=CompetitionConfig(**self.config['mt_competition']),
                                     readout_radius=self.config['mt_readout_radius'])
                     if self.config['mt_backend']=='python_spiking' else
                         DirectionMT(self.ops,self.projection,width,height,self.config['mt_radius']))
        if isinstance(self.intrinsics,str):
            self.intrinsics=json.loads(Path(self.intrinsics).read_text(encoding='utf-8'))
        if layers['mstd']:
            count=self.config['mstd_template_count']
            if self.intrinsics is not None:
                spec=V1Spec(width,height,self.projection.directions_rad,**self.intrinsics)
                self.centers=tuple(horizontal_centers(spec,np.linspace(-20,20,count)))
            else:
                # Pixel-space template activities remain meaningful without camera calibration.
                # Never invent focal lengths or publish uncalibrated heading angles.
                spec=SimpleNamespace(width=width,height=height,fx_px=None,fy_px=None,
                                     cx_px=(width-1)/2,cy_px=(height-1)/2)
                self.centers=tuple((float(x),(height-1)/2) for x in np.linspace(0,width-1,count))
            self.mstd=TensorMSTd(self.ops,spec,self.centers,
                                 config=DynamicsConfig(**self.config['mstd_dynamics']),
                                 validity_config=ValidityConfig(**self.config['mstd_validity']),
                                 readout_config=ReadoutConfig(**self.config['mstd_readout']))
        self.heading_weighting=(ReliabilityHeadingWeighting(self.ops,width,height,self.mt.gate,
                                self.config['mt_direction_readout']['gate_sha256'],
                                HeadingWeightingConfig(**self.config['heading_weighting']),
                                self.config['mt_direction_readout']['model_sha256'])
                                if self.config['heading_weighting']['enabled'] else None)
        if self.heading_weighting and self.heading_weighting.corrected:
            if self.config['mt_direction_readout']['mode']!='constraint_residual' or self.config['mt_direction_readout']['motion_gate_enabled'] or self.config['mt_direction_readout']['rescue_enabled']:
                raise ValueError('corrected reliability requires frozen corrected direction and hard gate/rescue disabled')
        self.heading_feedback = (HeadingFeedback(self.ops, self.mstd, self.mt.units,
                                 self.config['spiking']['dt_ms'],
                                 HeadingFeedbackConfig(**self.config['heading_feedback']))
                                 if self.config['heading_feedback']['enabled'] else None)
        self.feedback_controller=None
        self.spike_observer=None
        self.feedback_delay=(DelayLine(self.ops,(4,8,height,width),self.config['spiking']['feedback_delay_ticks'])
                             if self.config['mt_backend']=='python_spiking' else None)
        self.reset()

    def reset(self):
        if self.v1:self.v1.reset()
        if self.mstd:self.mstd.reset()
        if self.mt and hasattr(self.mt,'reset'):self.mt.reset()
        if self.feedback_delay:self.feedback_delay.reset()
        if self.heading_feedback:self.heading_feedback.reset()
        if self.heading_weighting:self.heading_weighting.reset()
        self.feedback_state = None
        self.ticks=0
        self.last_timestamp=None
        self.frames=0

    def set_feedback(self,controller=None):
        """controller(context) -> optional dict of device arrays shaped 8,H,W.

        exc_current/inh_current modulate E/I neurons in Izhikevich current units.
        feedback_exc_events/feedback_inh_events deliver weighted nonnegative
        synaptic events onto MT-E with their own exponential conductance states.

        Called at tick END with owned snapshots. Currents arrive after the
        configured delay, so the controller cannot affect the tick it observes.
        This interface does not assert any specific biological feedback rule.
        """
        if self.feedback_delay is None:raise ValueError('feedback requires python_spiking')
        if controller is not None and not callable(controller):raise ValueError('controller must be callable')
        self.feedback_controller=controller

    def set_spike_observer(self,observer=None):
        if self.feedback_delay is None:raise ValueError('spike observer requires python_spiking')
        if observer is not None and not callable(observer):raise ValueError('observer must be callable')
        self.spike_observer=observer

    def _spiking_frame(self,raw,timestamp_s):
        op=self.ops
        dt_ms=self.config['spiking']['dt_ms'];dt=dt_ms/1000
        count=round(self.config['frame_ms']/dt_ms)
        totals={k:op.zeros(shape) for k,shape in (('v1',self.mt.input_shape),('exc',self.mt.shape),('inh',self.mt.shape))}
        if self.mt.competition:
            totals['competition'] = op.zeros(self.mt.shape)
        mst=None
        capture_feedback = self.heading_feedback is not None and self.config['monitors']['heading_feedback']
        feedback_rows = []
        first_tick = self.ticks
        for i in range(count):
            arriving=self.feedback_delay.read()
            spikes=self.mt.tick(arriving)
            export_state=(not op.torch or not op.device.startswith('cuda')
                          or self.feedback_controller is not None or i==count-1)
            mt=self.mt.readout(host_evidence=export_state)
            # Neural receivers can consume events directly; the temporary rate
            # MSTd adapter ignores these extra fields. Receivers own their delays.
            mt.update(spikes=spikes['exc'],inh_spikes=spikes['inh'])
            if self.mt.competition:
                mt['competition_spikes'] = spikes['competition']
            mst=(self.mstd.step(mt,dt,return_state=export_state) if isinstance(self.mstd,TensorMSTd)
                 else self.mstd.step(mt,dt) if self.mstd else None)
            end=timestamp_s+(i+1)*dt
            outgoing=op.zeros((4,*self.mt.shape))
            if self.feedback_controller:
                context={'tick':self.ticks,'timestamp_s':end,
                         'mt':{k:op.copy(v) if hasattr(v,'shape') else v for k,v in mt.items()},
                         'spikes':{k:op.copy(v) for k,v in spikes.items()},'mstd':deepcopy(mst)}
                response=self.feedback_controller(context)
                if response is not None:
                    keys=('exc_current','inh_current','feedback_exc_events','feedback_inh_events')
                    if not isinstance(response,dict) or set(response)-set(keys):
                        raise ValueError('feedback must return known current/synaptic event arrays or None')
                    for j,key in enumerate(keys):
                        if key in response:
                            value=op.array(response[key])
                            if (tuple(value.shape)!=self.mt.shape or not finite(op,value)
                                or (j>=2 and not bool((value>=0).all()))):raise ValueError('invalid feedback current/event')
                            outgoing[j]=value
            if self.heading_feedback:
                outgoing[2] += self.heading_feedback.step(mt)
                if capture_feedback:
                    feedback_rows.append(self.heading_feedback.tick_diagnostics(arriving[2], self.mt.feedback_ge.g))
            self.feedback_delay.write(outgoing)
            for k in totals:totals[k]+=spikes[k]
            if self.spike_observer:self.spike_observer(self.ticks,end,{k:op.copy(v) for k,v in spikes.items()})
            self.ticks+=1
        result={**mt,'direction_rates':totals['exc']/self.interval,'inh_rates':totals['inh']/self.interval,
                'exc_counts':totals['exc'],'inh_counts':totals['inh'],'v1_counts':totals['v1']}
        if self.mt.competition:
            result.update(competition_rates=totals['competition']/self.interval,
                          competition_counts=totals['competition'])
        if self.config['monitors']['neural_state']:result.update(self.mt.diagnostics())
        if capture_feedback:
            feedback = self.heading_feedback.state
            self.feedback_state = {key:op.copy(feedback[key]) for key in ('weights','support','generated')}
            self.feedback_state.update(arrived=op.copy(arriving[2]), conductance=op.copy(self.mt.feedback_ge.g),
                                       ticks=op.stack(feedback_rows), first_tick=first_tick,
                                       timestamps_s=[timestamp_s+(i+1)*dt for i in range(count)])
        return result,mst

    def step(self,value,timestamp_s,image_for_weighting=None):
        if not isfinite(timestamp_s) or timestamp_s<0:raise ValueError('invalid timestamp')
        if self.last_timestamp is not None and abs(timestamp_s-self.last_timestamp-self.interval)>max(1e-9,self.interval*1e-6):
            raise ValueError('fixed frame cadence required')
        with self.ops.torch.inference_mode() if self.ops.torch else nullcontext():
            raw=self.v1.step(value,timestamp_s) if self.v1 else self.ops.array(value)
            if tuple(raw.shape)!=(3,28,self.height,self.width):raise ValueError('expected SFYX V1 rates')
            if self.config['mt_backend']=='python_spiking':
                # Reject bad external/scaled rates before asynchronous Poisson sampling.
                self.mt.set_rates(raw)
                validation=self.ops.validation_scope() if self.ops.torch and self.ops.device.startswith('cuda') else nullcontext()
                with validation:mt,mst=self._spiking_frame(raw,timestamp_s)
            else:
                if self.mt and getattr(self.mt,'rescue',None):
                    mt=self.mt.step(raw,image=value if self.v1 else image_for_weighting)
                else:mt=self.mt.step(raw) if self.mt else None
                weighting_state=None
                if self.heading_weighting:
                    mst_input,weighting_state=self.heading_weighting.apply(mt,raw,value if self.v1 else image_for_weighting)
                else:mst_input=mt
                mst=self.mstd.step(mst_input,self.interval) if self.mstd else None
                if mst is not None and self.config['mt_backend']=='learned_continuous':
                    from .readout import heading_readout
                    candidate=heading_readout(mst['activity'],self.mstd.centers,self.mstd.spec,
                                              mst['winner_index'],True,self.mstd.readout_config)
                    mst['candidate_alpha_x_deg']=candidate['alpha_x_deg']
                    mst['candidate_alpha_y_deg']=candidate['alpha_y_deg']
        self.frames+=1
        self.last_timestamp=timestamp_s
        state = {'timestamp_s':timestamp_s,'available_timestamp_s':timestamp_s+self.interval,
                 'v1':raw,'mt':mt,'mstd':mst}
        if self.feedback_state is not None:
            state['heading_feedback'] = self.feedback_state
        if self.heading_weighting:state['heading_weighting']=weighting_state
        return state

    def description(self):
        return {'layers':self.config['layers'],'backend':self.ops.backend,'device':self.ops.device,
                'execution':{'numpy_version':np.__version__,
                             'torch_version':str(self.ops.torch.__version__) if self.ops.torch else None,
                             'cuda_version':self.ops.torch.version.cuda if self.ops.torch else None,
                             'gpu_name':self.ops.torch.cuda.get_device_name(self.ops.device)
                             if self.ops.torch and self.ops.device.startswith('cuda') else None,
                             'neural_dtype':'float32'},
                'mt_backend':self.config['mt_backend'],
                'mt_direction_readout':self.mt.description() if self.config['mt_backend']=='learned_continuous' else None,
                'heading_weighting':self.heading_weighting.description() if self.heading_weighting else {'enabled':False},
                'mt_spatial':self.config['mt_spatial'],
                'mt_readout_radius':self.config['mt_readout_radius'],
                'mt_competition':self.config['mt_competition'],
                'heading_feedback':{**self.config['heading_feedback'],
                    'delay_ticks':self.config['spiking']['feedback_delay_ticks'],
                    'target':'MT-E fast excitatory conductance',
                    'source':'supported continuous MSTd population activity',
                    'generation_time':'tick end, after MSTd update',
                    'increment_units':'effective conductance increment per neural tick'},
                'mt_competition_neuron':(dict(COMPETITION_NEURON_PARAMETERS) if self.mt and
                                       getattr(self.mt,'competition',None) else None),
                'mstd_validity':self.config['mstd_validity'],
                'mstd_readout':self.config['mstd_readout'],
                'mstd_dynamics':self.config['mstd_dynamics'],
                'neural':({**self.config['spiking'],'ticks':self.ticks,
                           'mstd_type':'continuous-rate adapter advanced every neural tick',
                           'feedback':'delayed E/I current modulation or synaptic events onto MT-E; disabled by default',
                           'spike_timestamps':'tick end; V1 multiple Poisson events retained',
                           'synapses':'fast exponential E/I conductance, project units; no slow receptors'}
                          if self.config['mt_backend']=='python_spiking' else None),
                'width':self.width,'height':self.height,'frame_interval_s':self.interval,
                'v1':self.v1.provenance() if self.v1 else {'source':'replayed_continuous_v1'},
                'mstd_template_centers_px':[list(c) for c in self.centers],
                'mstd_template_coordinates':'camera-bearing grid' if self.intrinsics is not None else 'pixel grid',
                'intrinsics_px':self.intrinsics,'bearing_calibrated':self.intrinsics is not None}
