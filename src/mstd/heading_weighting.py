"""Optional frozen confidence times native amplitude, downstream of actual MT."""
from collections import deque
from dataclasses import dataclass,asdict
import numpy as np
from .learned_mt import read_frozen
from .direction_reliability import observable_fields,confidence


@dataclass(frozen=True)
class HeadingWeightingConfig:
    enabled: bool = False
    model_path: str = ''
    model_sha256: str = ''
    stimulus_path: str = ''  # Optional exact companion image DAT for V1 replay.

    def __post_init__(self):
        if type(self.enabled) is not bool:raise ValueError('heading weighting enabled must be boolean')
        if not isinstance(self.model_path,str) or not isinstance(self.stimulus_path,str):raise ValueError('weighting paths must be strings')
        if not isinstance(self.model_sha256,str) or (self.model_sha256 and (len(self.model_sha256)!=64 or any(x not in '0123456789abcdef' for x in self.model_sha256))):raise ValueError('invalid reliability checksum')
        if self.enabled and not (self.model_path and self.model_sha256):raise ValueError('enabled weighting needs frozen reliability model/hash')


class ReliabilityHeadingWeighting:
    def __init__(self,ops,width,height,gate,gate_sha256,config,direction_sha256=None):
        self.ops,self.width,self.height,self.gate,self.config=ops,width,height,gate,config
        self.model=read_frozen(config.model_path,config.model_sha256)
        if self.model.get('schema') not in ('local-direction-reliability-v1','corrected-direction-reliability-v1') or self.model['frozen_gate_sha256']!=gate_sha256:
            raise ValueError('reliability model and frozen feature gate mismatch')
        self.corrected=self.model['schema']=='corrected-direction-reliability-v1'
        if self.corrected and self.model['frozen_direction_sha256']!=direction_sha256:raise ValueError('corrected reliability direction checksum mismatch')
        self.reset()

    def reset(self):self.images=deque(maxlen=5)

    def apply(self,mt,raw,image):
        if image is None:raise ValueError('reliability weighting requires the original image for each V1 frame')
        im=np.asarray(self.ops.host(image) if hasattr(image,'detach') else image)
        if im.dtype!=np.uint8 or im.shape not in ((self.height,self.width),(self.height,self.width,3)):
            raise ValueError('reliability image must be original uint8 HxW or RGB')
        # Preserve source V1 RGB convention; RGB confidence remains domain transfer.
        gray=im.astype(float)@np.array([.1299,.587,.114]) if im.ndim==3 else im
        self.images.append(gray.copy())
        if self.corrected:
            from .corrected_reliability import corrected_features,corrected_confidence
            local=dict(vectors=self.ops.host(mt['vectors']),direction_constraints=mt['direction_constraints'])
            prob=corrected_confidence(self.model,corrected_features(self.ops.host(raw),self.images[0],self.gate,local))
        else:
            features,_,_=observable_fields(self.ops.host(raw),self.images[0],self.gate)
            prob=confidence(self.model,features)
        actual=self.ops.host(mt['vectors'])
        # Same float32 original field as recorded replay; compute product in float64.
        votes=self.ops.array(np.asarray(actual,dtype=float)*prob[None])
        inp=dict(vectors=votes,support_vectors=mt['vectors'],evidence=mt['evidence'])
        state=dict(confidence=self.ops.array(prob),vectors=votes)
        return inp,state

    def description(self):
        return dict(**asdict(self.config),mode='reliable_native',feature_image_delay_frames=4,
                    computation_device='cpu',output_device=self.ops.device,
                    inference_inputs=['raw V1','past/current original image','current corrected MT'],
                    confidence_target='corrected current direction error<=22.5deg on moving GT-defined positions' if self.corrected else 'legacy linear direction error<=22.5deg, not calibrated new-head probability',
                    support='original corrected MT vectors; evidence and activity coverage not confidence-scaled',
                    templates='unchanged',units='dimensionless voting evidence; not Hz or spikes')
