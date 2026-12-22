"""33-frame bounded streaming adapter. One instance per trajectory, integer ms."""
from collections import deque
from dataclasses import replace
from time import perf_counter
import numpy as np
from dual_planar_v01 import windows, measure, solve, join


class ContinuousPlanar:
    def __init__(self, sequence, intrinsics, short_source='airsim', long_source='airsim'):
        self.sequence = sequence
        self.k = intrinsics
        self.short_source = short_source
        self.long_source = long_source
        self.buffer = deque(maxlen=33)
        self.pending = {}
        self.last_ms = None

    def push(self, ms, gray, depths):
        """Submit one 26 ms slot. Use None for a known dropped frame. Depths use metric Z."""
        if not isinstance(ms, (int,np.integer)) or (self.last_ms is not None and ms-self.last_ms!=26):
            raise ValueError('expected consecutive 26 ms slots; supply None for missing images')
        if gray is not None and (gray.shape!=(48,160) or gray.dtype!=np.uint8):
            raise ValueError('expected uint8 gray 160x48')
        start=perf_counter()
        z={key:np.array(value,copy=True) for key,value in depths.items() if value is not None}
        self.buffer.append((int(ms),None if gray is None else gray.copy(),z))
        self.last_ms=int(ms)
        if len(self.buffer)<9:
            return None

        def branch(label,offset,source):
            center=self.buffer[-1-offset]
            w=windows(self.sequence,[r[0] for r in self.buffer],center[0])[label]
            motion=None
            if all(i>=0 and self.buffer[i][1] is not None for i in w.indices):
                # Only the nine selected frames are read by measure.
                images=np.stack([self.buffer[i][1] for i in w.indices])
                motion=measure(images,replace(w,indices=tuple(range(9))))
            key=(self.sequence,center[0],source)
            return solve(w,motion,{key:center[2].get(source)},source,self.k),motion

        # A short result waits exactly 12 input slots for its matching long branch.
        if len(self.buffer)>=21:
            short,sm=branch('short',4,self.short_source)
            self.pending[short['center_ms']]=(short,sm)
        if len(self.buffer)<33:
            return None
        long,lm=branch('long',16,self.long_source)
        short,sm=self.pending.pop(long['center_ms'])
        paired=join(short,long)
        paired.update(compute_ms=(perf_counter()-start)*1000)
        return paired,short,long,sm,lm
