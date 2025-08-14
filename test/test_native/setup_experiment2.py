"""
实验2的构建脚本 - 编译调用导出的 at:: 函数的代码
预期: 编译成功
"""
from torch.utils.cpp_extension import CppExtension, BuildExtension
from setuptools import setup

setup(
    name='experiment_exported_call',
    ext_modules=[
        CppExtension(
            name='experiment_exported_call',
            sources=['experiment_exported_call.cpp'],
            extra_compile_args={
                'cxx': ['-O2', '-std=c++17'],
            },
        ),
    ],
    cmdclass={'build_ext': BuildExtension.with_options(use_ninja=False)},
)
