"""ConvONet tri-plane occupancy head, vendored from
autonomousvision/convolutional_occupancy_networks (MIT). See ./LICENSE.

Public API:
    ConvONetTriplane(...) — standalone encoder + tri-plane + decoder module.
        See triplane.py for kwargs.
"""
from .triplane import ConvONetTriplane

__all__ = ['ConvONetTriplane']
