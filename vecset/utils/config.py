"""Config loader: base YAML + experiment YAML + CLI dot-notation overrides.

Usage:
    cfg = load_config('configs/chairs_sdf.yaml', overrides=['batch_size=16', 'epochs=100'])
    # cfg is an argparse.Namespace so it works with existing misc/lr_sched helpers
"""

import argparse
import sys
from pathlib import Path

from omegaconf import OmegaConf


def load_config(config_path: str, overrides: list = None) -> argparse.Namespace:
    """Load base config, merge experiment config, apply CLI overrides.

    Returns an argparse.Namespace (not OmegaConf) so that existing helpers
    (misc.init_distributed_mode, lr_sched, etc.) can mutate it freely.
    """
    base_path = Path(__file__).parent.parent / 'configs' / 'base.yaml'
    cfg = OmegaConf.load(str(base_path))
    cfg = OmegaConf.merge(cfg, OmegaConf.load(config_path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return argparse.Namespace(**OmegaConf.to_container(cfg, resolve=True))


def save_config(cfg: argparse.Namespace, output_dir: str) -> None:
    """Save the resolved config to <output_dir>/config.yaml for reproducibility."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    d = OmegaConf.create(vars(cfg))
    with open(Path(output_dir) / 'config.yaml', 'w') as f:
        f.write(OmegaConf.to_yaml(d))
