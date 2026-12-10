# Vendored from https://github.com/1zb/sdf_gen (mesh2sdf2_cuda, commit 6890bcc, MIT),
# itself adapted from DualSDF. Used by data_prep/preprocess_shapenetcore.py as
# `mesh2sdf.mesh2sdf_gpu`. Changes vs upstream:
#   - GPU arch comes from TORCH_CUDA_ARCH_LIST (upstream hardcoded sm_70/80/90; Horizon is sm_100)
#   - no -std flag: torch's cpp_extension picks the standard its headers need (C++20 as of
#     torch 2.15; upstream forced c++11)
#   - Tensor::data<T>() -> data_ptr<T>() in mesh2sdf_kernel.cu
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    ext_modules=[
        CUDAExtension(
            'mesh2sdf', ['mesh2sdf_kernel.cu'],
            extra_compile_args={'cxx': ['-ffast-math'], 'nvcc': []},
        )
    ],
    cmdclass={'build_ext': BuildExtension},
)
