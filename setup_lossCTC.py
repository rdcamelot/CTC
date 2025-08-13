from setuptools import setup, Extension
from torch.utils import cpp_extension

# 定义 LossCTC.cpp 需要的编译标志
extra_compile_args = []
if cpp_extension.IS_WINDOWS:
    extra_compile_args = ['/O2', '/std:c++17']
else:
    extra_compile_args = ['-O3', '-std=c++17']

setup(
    name='LossCTC',
    ext_modules=[
        cpp_extension.CppExtension(
            'LossCTC', 
            ['LossCTC.cpp', 'lossCTC_wrapper.cpp'],
            extra_compile_args=extra_compile_args,
            # 添加预处理器定义，确保使用正确的头文件
            define_macros=[
                ('AT_PER_OPERATOR_HEADERS', None),  # 使用具体的算子头文件
                ('TORCH_ASSERT_ONLY_METHOD_OPERATORS', None)  # 限制操作符调用
            ]
        )
    ],
    cmdclass={'build_ext': cpp_extension.BuildExtension},
    author="Based on PyTorch CTC Loss implementation",
    description="Compiled LossCTC.cpp with Python bindings for optimization experiments"
)
