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
from .v1_quadrature import (
    QuadratureV1Config,
    QuadratureV1,
)
from .causal_v1 import (
    CausalV1Config,
    CausalMotionEnergyV1,
    causal_gamma_kernels,
)
from .retinotopic_v1 import (
    exact_hermite_kernels,
    extract_dense_v1_sites,
    extract_hermite_v1_sites,
    retinotopic_grid,
)
from .mt_to_mstd import (
    MSTdConfig,
    MSTdPopulation,
    build_mt_to_mstd_weights,
)
from .depth_mstd_vz import (
    DepthMSTdVzConfig,
    DepthModulatedMSTdVz,
    DepthMSTdYawConfig,
    DepthModulatedMSTdYaw,
)
from .spiking_mstd import (
    SpikingMSTdConfig,
    SpikingPopulationLayer,
)
from .reichardt_mt import (
    ReichardtMTConfig,
    ReichardtV1ToMT,
    build_halfpx_velocity_lattice,
    build_v1_gabor_bank,
)
from .spiking_cortex_b82 import (
    SpikingCortexB82Config,
    UnifiedSpikingCortexB82,
    lif_minicolumn_layer,
    spike_population_expectation,
)

__all__ = [
    'MTConfig',
    'VelocityLattice',
    'FeedforwardMT',
    'build_steerable_v1_to_mt_weights',
    'QuadratureV1Config',
    'QuadratureV1',
    'CausalV1Config',
    'CausalMotionEnergyV1',
    'causal_gamma_kernels',
    'retinotopic_grid',
    'extract_dense_v1_sites',
    'exact_hermite_kernels',
    'extract_hermite_v1_sites',
    'MSTdConfig',
    'MSTdPopulation',
    'build_mt_to_mstd_weights',
    'DepthMSTdVzConfig',
    'DepthModulatedMSTdVz',
    'DepthMSTdYawConfig',
    'DepthModulatedMSTdYaw',
    'SpikingMSTdConfig',
    'SpikingPopulationLayer',
    'ReichardtMTConfig',
    'ReichardtV1ToMT',
    'build_v1_gabor_bank',
    'build_halfpx_velocity_lattice',
    'SpikingCortexB82Config',
    'UnifiedSpikingCortexB82',
    'lif_minicolumn_layer',
    'spike_population_expectation',
]
