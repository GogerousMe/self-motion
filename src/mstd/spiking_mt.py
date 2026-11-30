"""In-memory Python MT circuit: delayed Poisson input, E/I neurons, fast synapses."""
from math import exp
import numpy as np

from .neural import (SpikeConfig,DelayLine,PoissonEncoder,ExpConductance,
                     IzhikevichPopulation,nonnegative,finite)
from .mt_circuit import SpatialConfig, SpatialExcitation, CompetitionConfig, DirectionCompetition
from .readout_pooling import SpatialReadoutPool


class PythonSpikingMT:
    def __init__(self,op,projection,width,height,config=None,population_order=('exc','inh'),spatial_config=None,competition_config=None,readout_radius=0):
        self.op,self.projection=op,projection
        self.config=config or SpikeConfig()
        if type(readout_radius) is not int or readout_radius < 0:
            raise ValueError('nonnegative integer MT readout radius required')
        self.readout_radius = readout_radius
        self.readout_pool = SpatialReadoutPool(op, width, height, readout_radius) if readout_radius else None
        self.competition_config = competition_config or CompetitionConfig()
        required = {'exc', 'inh'}
        if self.competition_config.enabled:
            required.add('competition')
            if len(population_order) == 2:
                population_order = (*population_order, 'competition')
        if len(population_order) != len(required) or set(population_order) != required:
            raise ValueError('each MT population must update exactly once')
        self.population_order=tuple(population_order)
        self.shape=(8,height,width)
        self.input_shape=(3,28,height,width)
        w=np.array(projection.weights,np.float32)*projection.gain*self.config.input_weight
        self.positive=op.array(np.maximum(w,0));self.negative=op.array(np.maximum(-w,0))
        self.scales=op.array(projection.scale_weights)[:,None,None,None]
        self.units=op.array([(np.cos(a),np.sin(a)) for a in projection.directions_rad])
        self.encoder=PoissonEncoder(op,self.config.seed)
        self.exc=IzhikevichPopulation(op,self.shape)
        self.inh=IzhikevichPopulation(op,self.shape)
        self.ge=ExpConductance(op,self.shape,self.config.tau_exc_ms)
        self.gi=ExpConductance(op,self.shape,self.config.tau_inh_ms)
        self.drive_i=ExpConductance(op,self.shape,self.config.tau_exc_ms)
        self.feedback_ge=ExpConductance(op,self.shape,self.config.tau_exc_ms)
        self.feedback_gi=ExpConductance(op,self.shape,self.config.tau_inh_ms)
        self.input_delay=DelayLine(op,(2,*self.shape),self.config.delay_ticks)
        self.inhib_delay=DelayLine(op,self.shape,self.config.delay_ticks)
        self.spatial_config = spatial_config or SpatialConfig()
        self.spatial = (SpatialExcitation(op, projection.directions_rad, width, height, self.spatial_config)
                        if self.spatial_config.enabled and self.spatial_config.gain > 0 else None)
        self.competition = (DirectionCompetition(op, projection.directions_rad, width, height, self.competition_config)
                            if self.competition_config.enabled else None)
        self.reset()

    def reset(self):
        for part in (self.encoder,self.exc,self.inh,self.ge,self.gi,self.drive_i,self.feedback_ge,self.feedback_gi,self.input_delay,self.inhib_delay):part.reset()
        if self.spatial:
            self.spatial.reset()
        if self.competition:
            self.competition.reset()
        self.trace=self.op.zeros(self.shape)
        self.zero=self.op.zeros(self.shape)
        self.rates=None
        self.ticks=0

    def set_rates(self,rates):
        if tuple(rates.shape)!=self.input_shape or not nonnegative(self.op,rates):
            raise ValueError('expected finite nonnegative SFYX V1 rates')
        self.rates=rates*self.config.v1_rate_scale
        if not finite(self.op,self.rates):raise ValueError('scaled V1 rates overflow')

    def tick(self,feedback=None,v1_events=None):
        if self.rates is None:raise RuntimeError('set V1 rates before advancing')
        op,cfg=self.op,self.config
        if v1_events is None:events=self.encoder.sample(self.rates,cfg.dt_ms)
        else:
            events=v1_events
            if tuple(events.shape)!=self.input_shape or not nonnegative(op,events) or not bool((events==events.round()).all()):
                raise ValueError('V1 events must be nonnegative integer counts in SFYX layout')
        # Read ALL arrivals before either population is updated.
        arriving=self.input_delay.read()
        inhib=self.inhib_delay.read()*cfg.inhibition_weight
        ge=self.ge.step(arriving[0],cfg.dt_ms)
        gi=self.gi.step(inhib,cfg.dt_ms)
        drive_i=self.drive_i.step(arriving[1],cfg.dt_ms)
        feedback=op.zeros((4,*self.shape)) if feedback is None else feedback
        if tuple(feedback.shape)!=(4,*self.shape) or not finite(op,feedback) or not nonnegative(op,feedback[2:]):
            raise ValueError('invalid MT feedback: currents may be signed, synaptic events must be nonnegative')
        feedback_ge=self.feedback_ge.step(feedback[2],cfg.dt_ms)
        feedback_gi=self.feedback_gi.step(feedback[3],cfg.dt_ms)
        exc_conductance = ge + feedback_ge
        if self.spatial:
            exc_conductance = exc_conductance + self.spatial.arrive(cfg.dt_ms)
        inh_conductance = gi + feedback_gi
        if self.competition:
            competition_exc, competition_inh = self.competition.arrive(cfg.dt_ms)
            inh_conductance = inh_conductance + competition_inh
        kwargs=dict(dt_ms=cfg.dt_ms,substeps=cfg.substeps,reversal_exc=cfg.reversal_exc,reversal_inh=cfg.reversal_inh)
        inputs={'exc':(self.exc,exc_conductance,inh_conductance,feedback[0]),
                'inh':(self.inh,drive_i,self.zero,feedback[1])}
        if self.competition:
            inputs['competition'] = (self.competition.population, competition_exc, self.zero, self.zero)
        emitted={}
        for name in self.population_order:
            population,g_exc,g_inh,external=inputs[name]
            emitted[name]=population.step(g_exc,g_inh,external=external,**kwargs)
        exc,inh=emitted['exc'],emitted['inh']
        weighted=events*self.scales
        scaled=weighted.sum(dim=0) if op.torch else weighted.sum(axis=0)
        einsum=op.torch.einsum if op.torch else np.einsum
        self.input_delay.write(op.stack([einsum('fyx,fd->dyx',scaled,w) for w in (self.positive,self.negative)]))
        self.inhib_delay.write(inh)
        if self.spatial:
            self.spatial.emit(exc)
        if self.competition:
            self.competition.emit(exc, emitted['competition'])
        decay=exp(-cfg.dt_ms/cfg.trace_tau_ms)
        self.trace=self.trace*decay+exc*((1-decay)*1000/cfg.dt_ms)
        self.ticks+=1
        result = {'v1':events,'exc':exc,'inh':inh}
        if self.competition:
            result['competition'] = emitted['competition']
        return result

    def readout(self,host_evidence=True):
        op=self.op
        total=self.trace.sum(dim=0) if op.torch else self.trace.sum(axis=0)
        activity=self.trace/(1+total)
        unpooled_activity = activity
        if self.readout_pool is not None:
            activity = self.readout_pool(activity)
        einsum=op.torch.einsum if op.torch else np.einsum
        vectors=einsum('dyx,dc->cyx',activity,self.units)
        norm=(vectors*vectors).sum(dim=0).sqrt() if op.torch else np.sqrt((vectors*vectors).sum(axis=0))
        evidence=norm.mean()
        result = dict(activity=activity,vectors=vectors,evidence=float(evidence) if host_evidence else evidence,pooled_rates=self.trace)
        if self.readout_pool is not None:
            result['unpooled_activity'] = unpooled_activity
        return result

    def diagnostics(self):
        # Copy so external monitors/controllers cannot mutate persistent state.
        values = dict(
            exc_voltage=self.exc.v,inh_voltage=self.inh.v,exc_recovery=self.exc.u,inh_recovery=self.inh.u,
            exc_conductance=self.ge.g+self.feedback_ge.g,
            inh_conductance=self.gi.g+self.feedback_gi.g)
        if self.spatial_config.enabled:
            spatial = self.spatial.synapse.g if self.spatial else self.zero
            values['spatial_exc_conductance'] = spatial
            values['exc_conductance'] = values['exc_conductance'] + spatial
        if self.competition:
            circuit = self.competition
            values.update(competition_voltage=circuit.population.v,
                          competition_recovery=circuit.population.u,
                          competition_exc_conductance=circuit.exc_synapse.g,
                          competition_inh_conductance=circuit.inh_synapse.g)
            values['inh_conductance'] = values['inh_conductance'] + circuit.inh_synapse.g
        return {name:self.op.copy(value) for name,value in values.items()}
