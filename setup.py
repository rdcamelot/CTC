from setuptools import setup
from torch.utils.cpp_extension import CppExtension, BuildExtension
import torch

setup(
    name='ctc_loss_cpp',
    version='1.0.0',
    description='CTC Loss CPU implementation for PyTorch',
    ext_modules=[
        CppExtension(
            name='ctc_loss_cpp',
            sources=['simple_ctc.cpp'],  # 使用简化版本
            include_dirs=[
                # PyTorch 头文件目录
                torch.utils.cpp_extension.include_paths(),
            ],
            define_macros=[
                ('TORCH_EXTENSION_NAME', 'ctc_loss_cpp'),  # 定义模块名
            ],
        ),
    ],
    cmdclass={
        'build_ext': BuildExtension.with_options(use_ninja=False)  # 不使用ninja，使用标准构建
    },
    zip_safe=False,
)
