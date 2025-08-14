from setuptools import setup
from torch.utils.cpp_extension import CppExtension, BuildExtension

setup(
    name='ctc_ext',
    ext_modules=[
        CppExtension(
            name='ctc_ext',
            # wrapper ctc_ext.cpp includes ctc_loss_complete.cpp
            sources=['ctc_ext.cpp'],
            extra_compile_args={'cxx': ['-O3', '/std:c++17']},
        ),
    ],
    cmdclass={'build_ext': BuildExtension}
)

# 编译命令 python setup.py build_ext --inplace
