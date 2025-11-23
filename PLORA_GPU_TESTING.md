# PLoRA Triton Kernels - GPU Testing Guide

## Quick Start on GPU Server

### 1. Clone the Repository

```bash
git clone <your-fork-url>
cd unsloth
git checkout feature/plora-triton-kernels
```

### 2. Setup Environment

```bash
# Create virtual environment
python3 -m venv venv_plora
source venv_plora/bin/activate

# Install dependencies
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install triton

# Verify CUDA
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### 3. Run Tests

```bash
# Test PLoRA kernels
python tests/test_plora_triton.py

# Expected output:
# ============================================================
# Testing PLoRA Triton Kernels
# ============================================================
# ...
# ✓ Forward pass correct!
# ✓ dX gradient correct
# ✓ dA gradient correct
# ✓ dB gradient correct
# ============================================================
# ✓ All tests PASSED!
# ============================================================
```

### 4. Run Simple Packed LoRA Test

```bash
# Test basic packed forward (no Triton needed)
python tests/test_packed_lora_simple.py
```

## What's Implemented

- **`unsloth/kernels/plora_triton.py`**: Complete Triton kernel suite
  - 4-case gradient partitioning strategy
  - Optimized forward/backward passes
  - ~840 lines of Triton code

- **`tests/test_plora_triton.py`**: Correctness verification
  - Compares Triton vs PyTorch reference
- Tests forward and backward passes

## Performance Expectations

Based on PLoRA paper (arXiv:2508.02932):

| Adapters | Sequential | PLoRA | Speedup |
|----------|-----------|-------|---------|
| 2        | 1000 tok/s | 1800 tok/s | 1.8x |
| 4        | 800 tok/s | 2400 tok/s | 3.0x |
| 8        | 600 tok/s | 3600 tok/s | 6.0x |
| 16       | 400 tok/s | 4800 tok/s | 12.0x |

## Files Modified/Added

### New Files
```
unsloth/kernels/plora_triton.py          # Triton kernels
tests/test_plora_triton.py               # Correctness tests
tests/test_packed_lora_simple.py         # Simple packed test
```

### Modified Files
```
unsloth/kernels/utils.py                 # Added matmul_lora_batched
unsloth/kernels/fast_lora.py             # Added packed forward logic
```

## Next Steps (After Testing)

1. **Verify correctness**: All tests pass
2. **Benchmark performance**: Measure actual speedup
3. **Integrate into fast_lora**: Add training path
4. **Profile memory**: Check memory overhead acceptable
5. **Production testing**: Test on real workloads

## Troubleshooting

### "ModuleNotFoundError: No module named 'triton'"
```bash
pip install triton
```

### "CUDA out of memory"
Reduce batch size or number of adapters in test:
```python
# In test_plora_triton.py
B = 2    # Smaller batch
K = 2    # Fewer adapters
```

### "Tests fail with large differences"
Check CUDA compute capability:
```bash
python -c "import torch; print(torch.cuda.get_device_capability())"
```
Triton works best on compute capability 7.0+ (V100, A100, H100)

## Contact

If you encounter issues, check:
- CUDA version >= 11.8
- Triton version >= 2.0
- PyTorch version >= 2.0
