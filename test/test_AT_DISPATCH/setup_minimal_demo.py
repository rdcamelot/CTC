from setuptools import setup
from torch.utils.cpp_extension import CppExtension, BuildExtension

setup(
    name='minimal_dispatch_demo',
    ext_modules=[
        CppExtension(
            name='minimal_dispatch_demo',
            sources=['minimal_dispatch_demo.cpp'],
            extra_compile_args={'cxx': ['-O2', '/std:c++17']},
        ),
    ],
    cmdclass={'build_ext': BuildExtension}
)
