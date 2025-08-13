"""
完整 CTC Loss 扩展构建脚本
基于第四部分的完整包装器实现方案
"""
from torch.utils.cpp_extension import CppExtension, BuildExtension
from setuptools import setup
import torch

# 🎯 扩展配置
ext_modules = [
    CppExtension(
        name='ctc_loss_complete',
        sources=[
            'ctc_loss_complete.cpp',
        ],
        extra_compile_args={
            'cxx': ['-O3', '-std=c++17'],  # 优化和 C++17 支持
        },
        extra_link_args=[],
    )
]

# 📦 包设置
setup(
    name='ctc_loss_complete',
    version='1.0.0',
    author='GitHub Copilot',
    author_email='copilot@github.com',
    description='Complete CTC Loss implementation for PyTorch',
    long_description='A complete implementation of CTC Loss based on PyTorch internal code',
    ext_modules=ext_modules,
    cmdclass={
        'build_ext': BuildExtension.with_options(use_ninja=False)
    },
    python_requires='>=3.8',
    install_requires=[
        'torch>=1.9.0',
    ],
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: C++',
    ],
)
