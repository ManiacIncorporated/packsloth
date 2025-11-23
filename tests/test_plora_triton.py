"""
Test script for PLoRA Triton kernels.

Verifies correctness by comparing Triton implementation against PyTorch native operations.
"""

import torch
import sys
import os

# Import kernel module directly without going through unsloth.__init__
kernel_path = os.path.join(os.path.dirname(__file__), '..', 'unsloth', 'kernels')
sys.path.insert(0, kernel_path)

from plora_triton import packed_lora_forward_backward


def test_plora_correctness():
    """Test PLoRA kernels against PyTorch reference implementation."""
    
    # Skip if no CUDA
    if not torch.cuda.is_available():
        print("CUDA not available, skipping test")
        return
    
    # Test parameters
    B = 4    # batch
    S = 16   # sequence  
    In = 512 # input dim
    Out = 512 # output dim
    R = 8    # rank
    K = 2    # number of adapters
    
    device = torch.device('cuda')
    dtype = torch.float32
    
    # Create test inputs
    X = torch.randn(B, S, In, device=device, dtype=dtype, requires_grad=True)
    A_stack = torch.randn(K, R, In, device=device, dtype=dtype, requires_grad=True)
    B_stack = torch.randn(K, Out, R, device=device, dtype=dtype, requires_grad=True)
    s_stack = torch.ones(K, device=device, dtype=dtype)
    
    print("=" * 60)
    print("Testing PLoRA Triton Kernels")
    print("=" * 60)
    print(f"Batch: {B}, Sequence: {S}, Input: {In}, Output: {Out}")
    print(f"Rank: {R}, Adapters: {K}")
    print()
    
    # === Forward Pass ===
    print("Testing forward pass...")
    
    # Triton implementation
    Y_triton = packed_lora_forward_backward(X, A_stack, B_stack, s_stack)
    
    # Reference PyTorch implementation
    Y_ref = []
    for k in range(K):
        # Y_k = (X @ A_k.T) @ B_k.T * scale_k
        XA = torch.matmul(X, A_stack[k].T)  # [B, S, R]
        Y_k = torch.matmul(XA, B_stack[k].T)  # [B, S, Out]
        Y_k = Y_k * s_stack[k]
        Y_ref.append(Y_k)
    Y_ref = torch.stack(Y_ref)  # [K, B, S, Out]
    
    # Compare
    fwd_diff = torch.abs(Y_triton - Y_ref).max().item()
    fwd_rel_diff = (torch.abs(Y_triton - Y_ref) / (torch.abs(Y_ref) + 1e-8)).max().item()
    
    print(f"Forward max abs diff: {fwd_diff:.2e}")
    print(f"Forward max rel diff: {fwd_rel_diff:.2e}")
    
    if fwd_diff < 1e-4:
        print("✓ Forward pass correct!")
    else:
        print("✗ Forward pass FAILED!")
        return False
    
    print()
    
    # === Backward Pass ===
    print("Testing backward pass...")
    
    # Create gradient
    grad_output = torch.randn_like(Y_triton)
    
    # Triton backward
    X_triton = X.clone().detach().requires_grad_(True)
    A_triton = A_stack.clone().detach().requires_grad_(True)
    B_triton = B_stack.clone().detach().requires_grad_(True)
    
    Y_triton = packed_lora_forward_backward(X_triton, A_triton, B_triton, s_stack)
    Y_triton.backward(grad_output)
    
    # Reference backward
    X_ref = X.clone().detach().requires_grad_(True)
    A_ref = A_stack.clone().detach().requires_grad_(True)
    B_ref = B_stack.clone().detach().requires_grad_(True)
    
    Y_ref = []
    BS = B * S
    for k in range(K):
        XA = torch.matmul(X_ref, A_ref[k].T)
        Y_k = torch.matmul(XA, B_ref[k].T) * s_stack[k]
        Y_ref.append(Y_k)
    Y_ref = torch.stack(Y_ref)
    Y_ref.backward(grad_output)
    
    # Compare gradients
    print("\nGradient comparison:")
    
    # dX
    dx_diff = torch.abs(X_triton.grad - X_ref.grad).max().item()
    dx_rel_diff = (torch.abs(X_triton.grad - X_ref.grad) / (torch.abs(X_ref.grad) + 1e-8)).max().item()
    print(f"  dX max abs diff: {dx_diff:.2e}")
    print(f"  dX max rel diff: {dx_rel_diff:.2e}")
    
    # dA
    da_diff = torch.abs(A_triton.grad - A_ref.grad).max().item()
    da_rel_diff = (torch.abs(A_triton.grad - A_ref.grad) / (torch.abs(A_ref.grad) + 1e-8)).max().item()
    print(f"  dA max abs diff: {da_diff:.2e}")
    print(f"  dA max rel diff: {da_rel_diff:.2e}")
    
    # dB
    db_diff = torch.abs(B_triton.grad - B_ref.grad).max().item()
    db_rel_diff = (torch.abs(B_triton.grad - B_ref.grad) / (torch.abs(B_ref.grad) + 1e-8)).max().item()
    print(f"  dB max abs diff: {db_diff:.2e}")
    print(f"  dB max rel diff: {db_rel_diff:.2e}")
    
    # Check thresholds
    threshold = 1e-3
    all_correct = True
    
    if dx_diff > threshold:
        print("  ✗ dX gradient FAILED!")
        all_correct = False
    else:
        print("  ✓ dX gradient correct")
    
    if da_diff > threshold:
        print("  ✗ dA gradient FAILED!")
        all_correct = False
    else:
        print("  ✓ dA gradient correct")
    
    if db_diff > threshold:
        print("  ✗ dB gradient FAILED!")
        all_correct = False
    else:
        print("  ✓ dB gradient correct")
    
    print()
    print("=" * 60)
    if all_correct:
        print("✓ All tests PASSED!")
    else:
        print("✗ Some tests FAILED!")
    print("=" * 60)
    
    return all_correct


if __name__ == "__main__":
    success = test_plora_correctness()
    sys.exit(0 if success else 1)
