import os
import shutil
import warnings

from distutils.errors import DistutilsPlatformError
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

# Architectures:
#   sm_86 — Ampere  (RTX 30xx, A10, A100 PCIe 40GB)
#   sm_89 — Ada Lovelace (RTX 40xx)
#   sm_120 — Blackwell (RTX 50xx)
# Add more as needed; older arches are dropped because we require CUDA 12.8+.
CUDA_ARCH_FLAGS = [
    "-gencode=arch=compute_86,code=sm_86",
    "-gencode=arch=compute_89,code=sm_89",
    "-gencode=arch=compute_120,code=sm_120",
]

force_cuda = os.environ.get("FLASHPATCH_FORCE_CUDA", "0") == "1"
skip_cuda = os.environ.get("FLASHPATCH_SKIP_CUDA", "0") == "1"

missing_build_tools = []
if CUDA_HOME is None or not os.path.exists(os.path.join(CUDA_HOME, "bin", "nvcc.exe")):
    missing_build_tools.append("CUDA toolkit / nvcc")
if os.name == "nt" and shutil.which("cl") is None:
    missing_build_tools.append("MSVC cl.exe")

ext_modules = []
cmdclass = {}

if force_cuda and missing_build_tools:
    raise DistutilsPlatformError(
        "FLASHPATCH_FORCE_CUDA=1 requires native CUDA build tools, but these "
        "were not found: "
        + ", ".join(missing_build_tools)
        + ". On Windows, install Microsoft C++ Build Tools with the C++ workload "
        "and run this from a Developer PowerShell, or unset FLASHPATCH_FORCE_CUDA "
        "to install the Python fallback."
    )
elif skip_cuda:
    warnings.warn("FLASHPATCH_SKIP_CUDA=1 set; installing Python fallback only.")
elif missing_build_tools:
    warnings.warn(
        "Skipping FlashPatch CUDA extension because build tools are unavailable: "
        + ", ".join(missing_build_tools)
        + ". Install Microsoft C++ Build Tools and CUDA, or set FLASHPATCH_FORCE_CUDA=1 "
        + "to require a native build."
    )
else:
    ext_modules = [
        CUDAExtension(
            name="flashpatch._C",
            sources=[
                "csrc/launcher.cpp",
                "csrc/attention_kernel.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "--use_fast_math"] + CUDA_ARCH_FLAGS,
            },
        )
    ]
    cmdclass = {"build_ext": BuildExtension}

setup(
    name="flashpatch",
    version="0.1.0",
    packages=["flashpatch"],
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
