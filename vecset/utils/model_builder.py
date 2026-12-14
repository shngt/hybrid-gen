"""Unified model builder and helpers for both PointNet and VecSet architectures."""

import torch
import models as model_registry


def build_model(cfg, device='cpu'):
    """Build model from config, handling architecture-specific kwargs."""
    model_kwargs = dict(
        pc_size=cfg.model.point_cloud_size,
        num_pc_points=cfg.decoder.num_pc_points,
        use_checkpoint=getattr(cfg.model, 'use_checkpoint', False),
        use_normals=cfg.model.use_normals,
        latent_dim=cfg.model.latent_dim,
        enc_dims=list(cfg.model.enc_dims),
        enc_fc_dim=cfg.model.enc_fc_dim,
        sdf_hidden_dim=cfg.model.sdf_hidden_dim,
        n_sdf_layers=cfg.model.n_sdf_layers,
        sdf_dropout=cfg.model.sdf_dropout,
        sdf_skip_layer=cfg.model.sdf_skip_layer,
        pc_hidden_dim=cfg.model.pc_hidden_dim,
        pc_head_sizes=(list(cfg.decoder.pc_head_sizes)
                       if getattr(cfg.decoder, 'pc_head_sizes', None) else None),
        voxel_resolution=getattr(cfg.decoder, 'voxel_resolution', 0),
        voxel_base_channels=getattr(cfg.decoder, 'voxel_base_channels', 256),
        voxel_bottleneck_channels=getattr(cfg.decoder, 'voxel_bottleneck_channels', 4),
        occ_decoder_type=getattr(cfg.decoder, 'occ_decoder_type', 'none'),
        occ_private_dim=getattr(cfg.decoder, 'occ_private_dim', 0),
        use_dec_projections=getattr(cfg.model, 'use_dec_projections', False),
        qk_norm=getattr(cfg.model, 'qk_norm', False),
    )
    # ConvONet tri-plane head (PointNet arch only for now).
    if 'pointnet' in cfg.model.arch or 'deepsdf' in cfg.model.arch:
        cn = getattr(cfg.decoder, 'convonet', None)
        if cn is not None and getattr(cn, 'enabled', False):
            model_kwargs.update(
                use_convonet=True,
                convonet_c_dim=getattr(cn, 'c_dim', 32),
                convonet_plane_resolution=getattr(cn, 'plane_resolution', 64),
                convonet_encoder_hidden_dim=getattr(cn, 'encoder_hidden_dim', 32),
                convonet_encoder_n_blocks=getattr(cn, 'encoder_n_blocks', 5),
                convonet_unet_depth=getattr(cn, 'unet_depth', 4),
                convonet_unet_start_filts=getattr(cn, 'unet_start_filts', 32),
                convonet_unet_merge_mode=getattr(cn, 'unet_merge_mode', 'concat'),
                convonet_decoder_hidden_size=getattr(cn, 'decoder_hidden_size', 32),
                convonet_decoder_n_blocks=getattr(cn, 'decoder_n_blocks', 5),
                convonet_decoder_sample_mode=getattr(cn, 'decoder_sample_mode', 'bilinear'),
                convonet_padding=getattr(cn, 'padding', 0.1),
                convonet_coord_scale=getattr(cn, 'coord_scale', 0.5),
                convonet_scatter_type=getattr(cn, 'scatter_type', 'max'),
            )
    if 'xattn_pc' in cfg.model.arch:
        model_kwargs['pc_decoder_layers'] = getattr(cfg.decoder, 'pc_decoder_layers', 4)
    # Scatter occ decoder kwargs only apply to the VecSet patch_pc arch we wired
    if 'patch_pc' in cfg.model.arch:
        model_kwargs['occ_scatter_resolution'] = getattr(cfg.decoder, 'occ_scatter_resolution', 16)
        model_kwargs['occ_feature_dim'] = getattr(cfg.decoder, 'occ_feature_dim', 64)
    model = model_registry.__dict__[cfg.model.arch](**model_kwargs)
    model.to(device)
    return model


def load_checkpoint(model, ckpt_path):
    """Load checkpoint with old-key remapping support."""
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state = ckpt['model']
    # Remap old PointNet encoder key names
    if 'encoder.conv1.weight' in state:
        remap = {}
        for k, v in state.items():
            nk = k
            for i, old_i in enumerate(['1', '2', '3']):
                nk = nk.replace(f'encoder.conv{old_i}.', f'encoder.convs.{i}.')
                nk = nk.replace(f'encoder.bn{old_i}.', f'encoder.bns.{i}.')
            nk = nk.replace('encoder.bn4.', 'encoder.bn_fc.')
            remap[nk] = v
        state = remap
    # Remap old voxel_decoder → occ_decoder keys
    if any(k.startswith('voxel_decoder.') for k in state):
        state = {(k.replace('voxel_decoder.', 'occ_decoder.') if k.startswith('voxel_decoder.') else k): v
                 for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    return ckpt


def is_vecset(model):
    """Check if model is VecSet architecture (vs PointNet)."""
    return hasattr(model, 'encode') and not hasattr(model, 'encoder')


def encode(model, surface, surface_normals=None, use_normals=False):
    """Encode surface points → latent, handling both architectures.

    Returns latent suitable for decode_sdf() and decode_pc().
    For PointNet: flat vector [B, D]
    For VecSet: learned tokens [B, M, D] (after encode + learn)
    """
    if is_vecset(model):
        bottleneck = model.encode(surface)  # surface is [B, N, 3]
        x = model.learn(bottleneck['x'])
        return x
    else:
        enc_input = torch.cat([surface, surface_normals], dim=-1) if use_normals else surface
        return model.encoder(enc_input)


def decode_sdf(model, latent, query_points):
    """Query SDF values at points, handling both architectures.

    Args:
        latent: output from encode()
        query_points: [1, Q, 3]
    Returns:
        SDF values [1, Q]
    """
    if is_vecset(model):
        return model.decode(latent, query_points).squeeze(-1)
    else:
        return model.sdf_decoder(latent, query_points)


def decode_pc(model, latent):
    """Decode point cloud from latent, handling both architectures.

    Returns: [B, N, C] point cloud (C=3 or 6 for xyz+normals)
    """
    return model.pc_decoder(latent)
