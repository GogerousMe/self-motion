"""Biologically grounded V1 -> MT -> MSTd visual self-motion modules (bio-vision-v01).

All inter-layer communication uses nonnegative neural population firing rates
(no runtime pseudo-inverse, no 2x2 Lucas-Kanade inversion, no IRLS).
"""
from .v1_to_mt import (
    MTConfig,
    VelocityLattice,
    FeedforwardMT,
    build_steerable_v1_to_mt_weights,
)
from .mt_to_mstd import (
    MSTdConfig,
    MSTdPopulation,
    build_mt_to_mstd_weights,
)

__all__ = [
    'MTConfig',
    'VelocityLattice',
    'FeedforwardMT',
    'build_steerable_v1_to_mt_weights',
    'MSTdConfig',
    'MSTdPopulation',
    'build_mt_to_mstd_weights',
]
