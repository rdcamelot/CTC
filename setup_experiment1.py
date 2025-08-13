"""
实验1的构建脚本 - 尝试编译调用 at::native 函数的代码
预期: 编译失败，链接时找不到符号
"""
from torch.utils.cpp_extension import CppExtension, BuildExtension
from setuptools import setup

setup(
    name='experiment_native_call',
    ext_modules=[
        CppExtension(
            name='experiment_native_call',
            sources=['experiment_native_call.cpp'],
            extra_compile_args={
                'cxx': ['-O2', '-std=c++17'],
            },
        ),
    ],
    cmdclass={'build_ext': BuildExtension.with_options(use_ninja=False)},
)
