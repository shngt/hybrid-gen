"""Config loader: base YAML + experiment YAML + CLI dot-notation overrides.

Usage:
    python train.py configs/chairs_sdf.yaml
    python train.py configs/chairs_both.yaml optimizer.blr=1e-4 train.batch_size=8

Overrides use dot notation matching the YAML structure:
    train.epochs=100        optimizer.blr=2e-4      model.use_checkpoint=false
    decoder.active=[sdf,pc] decoder.lambda_pc=2.0   data.folder=/path/to/data
"""

from pathlib import Path
from omegaconf import OmegaConf


# Backward compat: convert old decoder.mode string to decoder.active list
_MODE_TO_ACTIVE = {
    'sdf':  ['sdf'],
    'pc':   ['pc'],
    'both': ['sdf', 'pc'],
    'occ':  ['occ'],
}


def _migrate_decoder_mode(cfg):
    """Convert legacy decoder.mode to decoder.active if needed."""
    if hasattr(cfg.decoder, 'mode') and cfg.decoder.mode in _MODE_TO_ACTIVE:
        OmegaConf.update(cfg, 'decoder.active', _MODE_TO_ACTIVE[cfg.decoder.mode])


def load_config(config_path: str, overrides: list = None) -> OmegaConf:
    """Load base config, merge experiment config, apply CLI overrides.

    Returns an OmegaConf DictConfig. Flat infrastructure keys (output_dir,
    resume, dist_*, etc.) are accessible directly as cfg.output_dir;
    experiment keys use dot notation: cfg.train.batch_size, cfg.optimizer.blr.
    """
    base_path = Path(__file__).parent.parent / 'configs' / 'base.yaml'
    cfg = OmegaConf.load(str(base_path))
    cfg = OmegaConf.merge(cfg, OmegaConf.load(config_path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    _migrate_decoder_mode(cfg)
    return cfg


def save_config(cfg, output_dir: str) -> None:
    """Save the resolved config to <output_dir>/config.yaml for reproducibility."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(output_dir) / 'config.yaml', 'w') as f:
        f.write(OmegaConf.to_yaml(cfg))
