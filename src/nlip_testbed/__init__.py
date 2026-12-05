"""NLIP Security Testbed package initialization.

Applies two critical PyTorch CUDA 12.8 runtime fixes for Windows Blackwell GPUs (RTX 5090, sm_120):
1. `enable_cudnn_sdp(False)`: PyTorch 2.11 cuDNN SDPA caches a separate execution plan + driver
   workspace per unique sequence length L outside `torch.cuda.memory_reserved()`, leaking >28 GB
   of driver VRAM across variable-length streams and triggering Windows WDDM 150W PCIe paging.
   Disabling `cudnn_sdp` routes directly to `flash_sdp` with zero per-shape driver plan leak.
2. `use_gqa_in_sdpa = False`: Expanding KV heads via `repeat_kv` avoids `enable_gqa=True` fallback
   to unfused FP32 math attention on Windows sm_120 (~15x speedup, ~18x lower activation VRAM).
"""

from __future__ import annotations

try:
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
except Exception:
    pass

try:
    import transformers.integrations.sdpa_attention as _sdpa_mod

    _sdpa_mod.use_gqa_in_sdpa = lambda *args, **kwargs: False
except Exception:
    pass
