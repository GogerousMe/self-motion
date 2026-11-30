"""Boundary-normalized spatial averaging of direction activity, on its device."""
import numpy as np


class SpatialReadoutPool:
    def __init__(self, ops, width, height, radius):
        if type(radius) is not int or radius < 0:
            raise ValueError('nonnegative integer readout radius required')
        if min(width, height) < 2:
            raise ValueError('readout geometry must be at least2x2')
        self.ops = ops
        self.radius = radius
        self.x_kernel = [1.0] * (2 * min(radius, width - 1) + 1)
        self.y_kernel = [1.0] * (2 * min(radius, height - 1) + 1)
        support = ops.array(np.ones((height, width), dtype=np.float32))
        self.counts = ops.correlate(ops.correlate(support, self.x_kernel, -1), self.y_kernel, -2)

    def __call__(self, activity):
        if self.radius == 0:
            return self.ops.copy(activity)
        pooled = self.ops.correlate(activity, self.x_kernel, -1)
        return self.ops.correlate(pooled, self.y_kernel, -2) / self.counts
