"""Shared model registry for analysis and visualization scripts."""
from pathlib import Path

DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent / 'output' / 'ae'

MODELS = {
    'pc_only':                   {'dir': 'pointnet_pc_1k',                          'sdf': False, 'pc': True},
    'sdf_only':                  {'dir': 'pointnet_sdf_1k',                         'sdf': True,  'pc': False},
    'joint_surfel':              {'dir': 'pointnet_both_surfel_1k',                 'sdf': True,  'pc': True},
    'joint_crosscons_ramp':      {'dir': 'pointnet_both_surfel_crosscons_ramp',     'sdf': True,  'pc': True},
    'joint_crosscons_unified':   {'dir': 'pointnet_both_surfel_crosscons_unified',  'sdf': True,  'pc': True},
    'joint_voxel':               {'dir': 'pointnet_both_surfel_voxel',              'sdf': True,  'pc': True},
    'joint_nosurfel':            {'dir': 'pointnet_both',                           'sdf': True,  'pc': True},
}
