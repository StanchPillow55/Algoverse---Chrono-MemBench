# Flash-Attention Fix for Google Colab

## Problem

Importing transformers fails with something like:

```
ImportError: .../flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so: undefined symbol: _ZN3c105ErrorC2ENS_14SourceLocation...
```

The installed `flash-attn` was compiled for a different PyTorch version than the one in the runtime.

## Fix

This project does not use Flash-Attention, so remove it:

```python
!pip uninstall -y flash-attn
```

Then choose **Runtime > Restart runtime**, run `%cd /content/Algoverse---Chrono-MemBench`, and continue from the Settings cell.

`pip install -e .` does not install `flash-attn`. It only comes with the optional `.[gpu]` extra, which compiles it from source and needs a CUDA toolchain, so skip that extra on Colab.

## If you want Flash-Attention for your own code

Build it against the PyTorch that is already installed (this can take a long time):

```python
!pip install ninja
!pip install --no-build-isolation --no-cache-dir flash-attn
```
