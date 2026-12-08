"""
env_guard.py  --  import this FIRST in any script that loads PyTorch/transformers.

SUMMARY
  Kaggle/Colab images ship with TensorFlow and JAX. If either gets imported it grabs ~75% of the GPU's memory,
  which made PyTorch run out of memory. We only use PyTorch, so we tell the libraries to stay out.
  Must be imported before torch / transformers / bm25s (those read these variables as they load).

AI Attribution: Code and syntax from Claude under my specifications and design choices. I reviewed the code and double checked any outputs.
"""
import os

for name, value in {
    "USE_TF": "0", "USE_JAX": "0", "USE_FLAX": "0", "JAX_PLATFORMS": "cpu",
    "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "TF_FORCE_GPU_ALLOW_GROWTH": "true",
}.items():
    os.environ.setdefault(name, value)
