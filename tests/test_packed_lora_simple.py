"""
Simple test for Packed LoRA kernel logic.
This test verifies the correctness of the batched LoRA computation
without importing the full Unsloth stack.
"""
import torch
import torch.nn as nn

def test_packed_lora_logic():
    """Test the packed LoRA logic with a simple manual implementation."""
    torch.manual_seed(42)
    
    # Configuration
    B = 4  # Batch size per adapter
    S = 10  # Sequence length
    D = 32  # Model dimension
    R = 8   # LoRA rank
    Out = 16  # Output dimension
    NumAdapters = 2
    
    # Total batch size
    TotalBatch = B * NumAdapters
    
    # Create input
    X = torch.randn(TotalBatch, S, D)
    
    # Create base layer
    base_weight = torch.randn(Out, D)
    
    # Create LoRA weights for each adapter
    A_list = [torch.randn(R, D) for _ in range(NumAdapters)]
    B_list = [torch.randn(Out, R) for _ in range(NumAdapters)]
    scales = [1.0 for _ in range(NumAdapters)]
    
    # Sequential computation (expected result)
    X_split = X.chunk(NumAdapters, dim=0)
    base_out = torch.matmul(X, base_weight.t())
    base_out_split = base_out.chunk(NumAdapters, dim=0)
    
    sequential_outputs = []
    for i in range(NumAdapters):
        Xi = X_split[i]
        Ai = A_list[i]
        Bi = B_list[i]
        scale = scales[i]
        
        # LoRA: X @ A.T @ B.T * scale
        lora_out = (Xi @ Ai.t()) @ Bi.t() * scale
        output = base_out_split[i] + lora_out
        sequential_outputs.append(output)
    
    expected_output = torch.cat(sequential_outputs, dim=0)
    
    # Packed computation (what we're testing)
    # Stack LoRA weights
    A_stack = torch.stack(A_list)  # [NumAdapters, R, D]
    B_stack = torch.stack(B_list)  # [NumAdapters, Out, R]
    s_stack = torch.tensor(scales)  # [NumAdapters]
    
    # Reshape X for batched computation
    X_packed = X.view(NumAdapters, B * S, D)  # [NumAdapters, B*S, D]
    
    # Batched LoRA computation
    # X_packed @ A.T -> [NumAdapters, B*S, R]
    XA = torch.bmm(X_packed, A_stack.transpose(1, 2))
    
    # XA @ B.T -> [NumAdapters, B*S, Out]
    delta = torch.bmm(XA, B_stack.transpose(1, 2))
    
    # Scale
    delta = delta * s_stack.view(-1, 1, 1)
    
    # Reshape back
    delta = delta.view(TotalBatch, S, Out)
    
    # Add to base output
    packed_output = base_out + delta
    
    # Compare
    diff = (packed_output - expected_output).abs().max()
    print(f"Max difference between packed and sequential: {diff.item():.2e}")
    
    tolerance = 1e-5
    if diff < tolerance:
        print("✓ Packed LoRA logic test PASSED!")
        return True
    else:
        print("✗ Packed LoRA logic test FAILED!")
        print(f"  Expected max diff < {tolerance:.2e}, got {diff.item():.2e}")
        return False

if __name__ == "__main__":
    success = test_packed_lora_logic()
    exit(0 if success else 1)
