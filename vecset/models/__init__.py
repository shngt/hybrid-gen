try:
    from .autoencoder import (
        learnable_vec1024x16_dim1024_depth24_nb,
        learnable_vec1024x32_dim1024_depth24_nb,
        point_vec1024x16_dim1024_depth24_nb,
        point_vec1024x32_dim1024_depth24_nb,
        learnable_vec1024_dim1024_depth24,
        point_vec1024_dim1024_depth24,
        learnable_vec1024x16_dim1024_depth24_nb_xattn_pc,
        learnable_vec512x16_dim512_depth8_nb_xattn_pc,
        learnable_vec512x16_dim512_depth8_nb_patch_pc,
        point_vec512x16_dim512_depth8_nb_patch_pc,
        learnable_vec1024x16_dim1024_depth24_nb_patch_pc,
        point_vec1024x16_dim1024_depth24_nb_patch_pc,
        point_vec1024x32_dim1024_depth24_nb_patch_pc,
    )
except ImportError:
    pass  # torch_cluster not available; VecSet architectures disabled

from .pointnet_ae import pointnet_deepsdf
try:
    from .rectified_flow import RectifiedFlow
except ImportError:
    pass  # rectified_flow module removed from working tree; flow disabled
