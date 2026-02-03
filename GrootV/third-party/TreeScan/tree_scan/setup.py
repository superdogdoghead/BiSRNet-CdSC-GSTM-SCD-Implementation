import os
from glob import glob
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

this_dir = os.path.dirname(os.path.abspath(__file__))

# 自动收集 csrc 下的 .cpp/.cu
sources = []
sources += glob(os.path.join(this_dir, "csrc", "*.cpp"))
sources += glob(os.path.join(this_dir, "csrc", "*.cc"))
sources += glob(os.path.join(this_dir, "csrc", "*.cu"))
sources += glob(os.path.join(this_dir, "csrc", "**", "*.cpp"), recursive=True)
sources += glob(os.path.join(this_dir, "csrc", "**", "*.cc"), recursive=True)
sources += glob(os.path.join(this_dir, "csrc", "**", "*.cu"), recursive=True)

# 去重
sources = sorted(list(set(sources)))

if len(sources) == 0:
    raise RuntimeError("No source files found under csrc/. Please check your TreeScan source tree.")

ext_modules = [
    CUDAExtension(
        name="tree_scan._C",
        sources=sources,
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3"],
        },
        include_dirs=[os.path.join(this_dir, "csrc")],
    )
]

setup(
    name="tree_scan",
    version="0.0.0",
    packages=find_packages(exclude=("build",)),
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
)
