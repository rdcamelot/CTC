from setuptools import setup, Extension
from torch.utils import cpp_extension

setup(name='experiment_custom_native',
      ext_modules=[cpp_extension.CppExtension('experiment_custom_native', ['experiment_custom_native.cpp'])],
      cmdclass={'build_ext': cpp_extension.BuildExtension})
