# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
PLoRA (Packed LoRA) Triton kernels for efficient multi-adapter training.

Based on "PLoRA: Efficient LoRA Hyperparameter Tuning for Large Models"
(arXiv:2508.02932)

Implements 4-case gradient partitioning strategy:
- Case 1: Gradient for LoRA B weight (dW_B)
- Case 2: Gradient for LoRA B input (d_XA) 
- Case 3: Gradient for LoRA A weight (dW_A)
- Case 4: Gradient for LoRA A input (dX_lora)
"""

import torch
import triton
import triton.language as tl
from .utils import torch_gpu_device

# ======================== Case 1: Gradient for LoRA B Weight ========================

@triton.jit
def _plora_case1_grad_B_weight_kernel(
    # Input pointers
    XA_ptr,      # [K, BS, R] - X @ A from forward pass
    dY_ptr,      # [K, BS, Out] - upstream gradient
    s_ptr,       # [K] - scales
    
    # Output pointers
    dB_ptr,      # [K, R, Out] - output gradient
    
    # Dimensions
    K, BS, R, Out,
    
    # Strides for XA [K, BS, R]
    stride_xa_k,
    stride_xa_bs,
    stride_xa_r,
    
    # Strides for dY [K, BS, Out]
    stride_dy_k,
    stride_dy_bs,
    stride_dy_out,
    
    # Strides for dB [K, R, Out]
    stride_db_k,
    stride_db_r,
    stride_db_out,
    
    # Block sizes
    BLOCK_BS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    """
    Case 1: Gradient for LoRA B weight.
    
    Paper strategy:
    - Partition along output dimension
    - Tile along output dimension
    - Keep LoRA rank in each tile
    
    Computation: dW_B[k, r, out] = sum_bs(XA[k, bs, r] * dY[k, bs, out]) * scale[k]
    """
    # Program IDs
    pid_k = tl.program_id(0)      # Adapter index
    pid_r = tl.program_id(1)      # Rank block
    pid_out = tl.program_id(2)    # Output dimension block
    
    # Compute offsets
    r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    out_offs = pid_out * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    
    # Masks
    r_mask = r_offs < R
    out_mask = out_offs < Out
    
    # Load scale for this adapter
    scale = tl.load(s_ptr + pid_k)
    
    # Accumulator for this (R, Out) tile
    acc = tl.zeros((BLOCK_R, BLOCK_OUT), dtype=tl.float32)
    
    # Reduce over batch*sequence dimension
    for bs_start in range(0, BS, BLOCK_BS):
        bs_offs = bs_start + tl.arange(0, BLOCK_BS)
        bs_mask = bs_offs < BS
        
        # Load XA tile: [BLOCK_BS, BLOCK_R]
        xa_ptrs = (XA_ptr + 
                   pid_k * stride_xa_k +
                   bs_offs[:, None] * stride_xa_bs +
                   r_offs[None, :] * stride_xa_r)
        xa = tl.load(xa_ptrs, mask=bs_mask[:, None] & r_mask[None, :], other=0.0)
        
        # Load dY tile: [BLOCK_BS, BLOCK_OUT]
        dy_ptrs = (dY_ptr +
                   pid_k * stride_dy_k +
                   bs_offs[:, None] * stride_dy_bs +
                   out_offs[None, :] * stride_dy_out)
        dy = tl.load(dy_ptrs, mask=bs_mask[:, None] & out_mask[None, :], other=0.0)
        
        # Accumulate: XA.T @ dY
        # Manually compute matrix multiply
        for i in range(BLOCK_R):
            for j in range(BLOCK_OUT):
                dot_product = tl.sum(xa[:, i] * dy[:, j])
                acc[i, j] += dot_product
    
    # Apply scale
    acc = acc * scale
    
    # Store result
    db_ptrs = (dB_ptr +
               pid_k * stride_db_k +
               r_offs[:, None] * stride_db_r +
               out_offs[None, :] * stride_db_out)
    tl.store(db_ptrs, acc, mask=r_mask[:, None] & out_mask[None, :])


def plora_case1_grad_B_weight(XA, dY, s, dB):
    """
    Python wrapper for Case 1 kernel.
    
    Args:
        XA: [K, BS, R] - X @ A from forward pass
        dY: [K, BS, Out] - upstream gradient
        s: [K] - scales
        dB: [K, R, Out] - output gradient buffer (pre-allocated)
    """
    K, BS, R = XA.shape
    _, _, Out = dY.shape
    
    # Block sizes
    BLOCK_BS = 64
    BLOCK_R = min(16, triton.next_power_of_2(R))
    BLOCK_OUT = 128
    
    # Grid dimensions
    grid = (K, triton.cdiv(R, BLOCK_R), triton.cdiv(Out, BLOCK_OUT))
    
    with torch_gpu_device(XA.device):
        _plora_case1_grad_B_weight_kernel[grid](
            XA, dY, s, dB,
            K, BS, R, Out,
            # XA strides
            XA.stride(0), XA.stride(1), XA.stride(2),
            # dY strides
            dY.stride(0), dY.stride(1), dY.stride(2),
            # dB strides
            dB.stride(0), dB.stride(1), dB.stride(2),
            # Block sizes
            BLOCK_BS=BLOCK_BS,
            BLOCK_R=BLOCK_R,
            BLOCK_OUT=BLOCK_OUT,
        )


# ======================== Case 2: Gradient for LoRA B Input ========================

@triton.jit
def _plora_case2_grad_B_input_kernel(
    # Input pointers
    dY_ptr,      # [K, BS, Out]
    B_ptr,       # [K, Out, R]
    s_ptr,       # [K]
    
    # Output pointers
    d_XA_ptr,    # [K, BS, R]
    
    # Dimensions
    K, BS, Out, R,
    
    # Strides for dY
    stride_dy_k,
    stride_dy_bs,
    stride_dy_out,
    
    # Strides for B
    stride_b_k,
    stride_b_out,
    stride_b_r,
    
    # Strides for d_XA
    stride_dxa_k,
    stride_dxa_bs,
    stride_dxa_r,
    
    # Block sizes
    BLOCK_BS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    """
    Case 2: Gradient for LoRA B input.
    
    Paper strategy:
    - Tile over sequence dimension
    - Tile over LoRA rank dimension
    - Reduce over output dimension (hidden dimension)
    
    Computation: d_XA[k, bs, r] = sum_out(dY[k, bs, out] * B[k, out, r]) * scale[k]
    """
    pid_k = tl.program_id(0)
    pid_bs = tl.program_id(1)
    pid_r = tl.program_id(2)
    
    bs_offs = pid_bs * BLOCK_BS + tl.arange(0, BLOCK_BS)
    r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    
    bs_mask = bs_offs < BS
    r_mask = r_offs < R
    
    scale = tl.load(s_ptr + pid_k)
    
    # Accumulator
    acc = tl.zeros((BLOCK_BS, BLOCK_R), dtype=tl.float32)
    
    # Reduce over output dimension
    for out_start in range(0, Out, BLOCK_OUT):
        out_offs = out_start + tl.arange(0, BLOCK_OUT)
        out_mask = out_offs < Out
        
        # Load dY: [BLOCK_BS, BLOCK_OUT]
        dy_ptrs = (dY_ptr +
                   pid_k * stride_dy_k +
                   bs_offs[:, None] * stride_dy_bs +
                   out_offs[None, :] * stride_dy_out)
        dy = tl.load(dy_ptrs, mask=bs_mask[:, None] & out_mask[None, :], other=0.0)
        
        # Load B: [BLOCK_OUT, BLOCK_R]
        b_ptrs = (B_ptr +
                  pid_k * stride_b_k +
                  out_offs[:, None] * stride_b_out +
                  r_offs[None, :] * stride_b_r)
        b = tl.load(b_ptrs, mask=out_mask[:, None] & r_mask[None, :], other=0.0)
        
        # Accumulate: dY @ B
        for i in range(BLOCK_BS):
            for j in range(BLOCK_R):
                dot_product = tl.sum(dy[i, :] * b[:, j])
                acc[i, j] += dot_product
    
    # Apply scale
    acc = acc * scale
    
    # Store
    dxa_ptrs = (d_XA_ptr +
                pid_k * stride_dxa_k +
                bs_offs[:, None] * stride_dxa_bs +
                r_offs[None, :] * stride_dxa_r)
    tl.store(dxa_ptrs, acc, mask=bs_mask[:, None] & r_mask[None, :])


def plora_case2_grad_B_input(dY, B, s, d_XA):
    """
    Python wrapper for Case 2 kernel.
    
    Args:
        dY: [K, BS, Out]
        B: [K, Out, R]
        s: [K]
        d_XA: [K, BS, R] - output buffer
    """
    K, BS, Out = dY.shape
    _, _, R = B.shape
    
    BLOCK_BS = 64
    BLOCK_R = min(16, triton.next_power_of_2(R))
    BLOCK_OUT = 128
    
    grid = (K, triton.cdiv(BS, BLOCK_BS), triton.cdiv(R, BLOCK_R))
    
    with torch_gpu_device(dY.device):
        _plora_case2_grad_B_input_kernel[grid](
            dY, B, s, d_XA,
            K, BS, Out, R,
            dY.stride(0), dY.stride(1), dY.stride(2),
            B.stride(0), B.stride(1), B.stride(2),
            d_XA.stride(0), d_XA.stride(1), d_XA.stride(2),
            BLOCK_BS=BLOCK_BS,
            BLOCK_R=BLOCK_R,
            BLOCK_OUT=BLOCK_OUT,
        )


# ======================== Case 3: Gradient for LoRA A Weight ========================

@triton.jit
def _plora_case3_grad_A_weight_kernel(
    # Input pointers
    X_ptr,       # [B, S, In] - input activations
    d_XA_ptr,    # [K, BS, R] - from Case 2
    
    # Output pointers
    dA_ptr,      # [K, In, R]
    
    # Dimensions
    K, B, S, In, R,
    
    # Strides for X
    stride_x_b,
    stride_x_s,
    stride_x_in,
    
    # Strides for d_XA
    stride_dxa_k,
    stride_dxa_bs,
    stride_dxa_r,
    
    # Strides for dA
    stride_da_k,
    stride_da_in,
    stride_da_r,
    
    # Block sizes
    BLOCK_BS: tl.constexpr,
    BLOCK_IN: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """
    Case 3: Gradient for LoRA A weight.
    
    Paper strategy:
    - Tile over sequence dimension of input activations
    - Tile over R dimension (output dimension of upstream gradients)
    - Use sequence as reduction axis
    
    Computation: dW_A[k, in, r] = sum_bs(X[bs, in] * d_XA[k, bs, r])
    """
    pid_k = tl.program_id(0)
    pid_in = tl.program_id(1)
    pid_r = tl.program_id(2)
    
    in_offs = pid_in * BLOCK_IN + tl.arange(0, BLOCK_IN)
    r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    
    in_mask = in_offs < In
    r_mask = r_offs < R
    
    BS = B * S
    
    # Accumulator
    acc = tl.zeros((BLOCK_IN, BLOCK_R), dtype=tl.float32)
    
    # Reduce over batch*sequence dimension
    for bs_start in range(0, BS, BLOCK_BS):
        bs_offs = bs_start + tl.arange(0, BLOCK_BS)
        bs_mask = bs_offs < BS
        
        # Convert BS index to (B, S) indices
        b_idx = bs_offs // S
        s_idx = bs_offs % S
        
        # Load X: [BLOCK_BS, BLOCK_IN]
        x_ptrs = (X_ptr +
                  b_idx[:, None] * stride_x_b +
                  s_idx[:, None] * stride_x_s +
                  in_offs[None, :] * stride_x_in)
        x = tl.load(x_ptrs, mask=bs_mask[:, None] & in_mask[None, :], other=0.0)
        
        # Load d_XA: [BLOCK_BS, BLOCK_R]
        dxa_ptrs = (d_XA_ptr +
                    pid_k * stride_dxa_k +
                    bs_offs[:, None] * stride_dxa_bs +
                    r_offs[None, :] * stride_dxa_r)
        dxa = tl.load(dxa_ptrs, mask=bs_mask[:, None] & r_mask[None, :], other=0.0)
        
        # Accumulate: X.T @ d_XA
        for i in range(BLOCK_IN):
            for j in range(BLOCK_R):
                dot_product = tl.sum(x[:, i] * dxa[:, j])
                acc[i, j] += dot_product
    
    # Store
    da_ptrs = (dA_ptr +
               pid_k * stride_da_k +
               in_offs[:, None] * stride_da_in +
               r_offs[None, :] * stride_da_r)
    tl.store(da_ptrs, acc, mask=in_mask[:, None] & r_mask[None, :])


def plora_case3_grad_A_weight(X, d_XA, dA):
    """
    Python wrapper for Case 3 kernel.
    
    Args:
        X: [B, S, In]
        d_XA: [K, BS, R]
        dA: [K, In, R] - output buffer
    """
    B, S, In = X.shape
    K, BS, R = d_XA.shape
    
    BLOCK_BS = 64
    BLOCK_IN = 128
    BLOCK_R = min(16, triton.next_power_of_2(R))
    
    grid = (K, triton.cdiv(In, BLOCK_IN), triton.cdiv(R, BLOCK_R))
    
    with torch_gpu_device(X.device):
        _plora_case3_grad_A_weight_kernel[grid](
            X, d_XA, dA,
            K, B, S, In, R,
            X.stride(0), X.stride(1), X.stride(2),
            d_XA.stride(0), d_XA.stride(1), d_XA.stride(2),
            dA.stride(0), dA.stride(1), dA.stride(2),
            BLOCK_BS=BLOCK_BS,
            BLOCK_IN=BLOCK_IN,
            BLOCK_R=BLOCK_R,
        )


# ======================== Case 4: Gradient for LoRA A Input ========================

@triton.jit
def _plora_case4_grad_A_input_kernel(
    # Input pointers
    d_XA_ptr,    # [K, BS, R]
    A_ptr,       # [K, R, In]
    
    # Output pointers
    dX_ptr,      # [B, S, In] - accumulated across adapters
    
    # Dimensions
    K, B, S, R, In,
    
    # Strides for d_XA
    stride_dxa_k,
    stride_dxa_bs,
    stride_dxa_r,
    
    # Strides for A
    stride_a_k,
    stride_a_r,
    stride_a_in,
    
    # Strides for dX
    stride_dx_b,
    stride_dx_s,
    stride_dx_in,
    
    # Block sizes
    BLOCK_BS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_IN: tl.constexpr,
):
    """
    Case 4: Gradient for LoRA A input.
    
    Paper strategy:
    - Tile along sequence dimension
    - Tile along rank dimension
    - Use rank as reduction axis ("concatenated LoRA rank")
    - Accumulate across all K adapters
    
    Computation: dX[bs, in] += sum_k(sum_r(d_XA[k, bs, r] * A[k, r, in]))
    """
    pid_bs = tl.program_id(0)
    pid_in = tl.program_id(1)
    
    bs_offs = pid_bs * BLOCK_BS + tl.arange(0, BLOCK_BS)
    in_offs = pid_in * BLOCK_IN + tl.arange(0, BLOCK_IN)
    
    BS = B * S
    bs_mask = bs_offs < BS
    in_mask = in_offs < In
    
    # Accumulator (accumulates across all K adapters)
    acc = tl.zeros((BLOCK_BS, BLOCK_IN), dtype=tl.float32)
    
    # Loop over adapters
    for k in range(K):
        # Inner accumulator for this adapter
        acc_k = tl.zeros((BLOCK_BS, BLOCK_IN), dtype=tl.float32)
        
        # Reduce over rank dimension
        for r_start in range(0, R, BLOCK_R):
            r_offs = r_start + tl.arange(0, BLOCK_R)
            r_mask = r_offs < R
            
            # Load d_XA: [BLOCK_BS, BLOCK_R]
            dxa_ptrs = (d_XA_ptr +
                        k * stride_dxa_k +
                        bs_offs[:, None] * stride_dxa_bs +
                        r_offs[None, :] * stride_dxa_r)
            dxa = tl.load(dxa_ptrs, mask=bs_mask[:, None] & r_mask[None, :], other=0.0)
            
            # Load A: [BLOCK_R, BLOCK_IN]
            a_ptrs = (A_ptr +
                      k * stride_a_k +
                      r_offs[:, None] * stride_a_r +
                      in_offs[None, :] * stride_a_in)
            a = tl.load(a_ptrs, mask=r_mask[:, None] & in_mask[None, :], other=0.0)
            
            # Accumulate: d_XA @ A
            for i in range(BLOCK_BS):
                for j in range(BLOCK_IN):
                    dot_product = tl.sum(dxa[i, :] * a[:, j])
                    acc_k[i, j] += dot_product
        
        # Add this adapter's contribution
        acc += acc_k
    
    # Convert BS index to (B, S)
    b_idx = bs_offs // S
    s_idx = bs_offs % S
    
    # Store with atomic add (for thread safety across tiles)
    for i in range(BLOCK_BS):
        if bs_offs[i] < BS:
            b_i = b_idx[i]
            s_i = s_idx[i]
            for j in range(BLOCK_IN):
                if in_offs[j] < In:
                    ptr = dX_ptr + b_i * stride_dx_b + s_i * stride_dx_s + in_offs[j] * stride_dx_in
                    tl.atomic_add(ptr, acc[i, j])


def plora_case4_grad_A_input(d_XA, A, dX):
    """
    Python wrapper for Case 4 kernel.
    
    Args:
        d_XA: [K, BS, R]
        A: [K, R, In]
        dX: [B, S, In] - output buffer (will be accumulated)
    """
    K, BS, R = d_XA.shape
    _, _, In = A.shape
    B, S, _ = dX.shape
    
    BLOCK_BS = 64
    BLOCK_R = min(16, triton.next_power_of_2(R))
    BLOCK_IN = 128
    
    grid = (triton.cdiv(BS, BLOCK_BS), triton.cdiv(In, BLOCK_IN))
    
    with torch_gpu_device(d_XA.device):
        _plora_case4_grad_A_input_kernel[grid](
            d_XA, A, dX,
            K, B, S, R, In,
            d_XA.stride(0), d_XA.stride(1), d_XA.stride(2),
            A.stride(0), A.stride(1), A.stride(2),
            dX.stride(0), dX.stride(1), dX.stride(2),
            BLOCK_BS=BLOCK_BS,
            BLOCK_R=BLOCK_R,
            BLOCK_IN=BLOCK_IN,
        )


# ======================== Forward Pass Kernel ========================

@triton.jit
def _plora_forward_kernel(
    # Input pointers
    X_ptr,       # [B, S, In]
    A_ptr,       # [K, R, In]
    B_ptr,       # [K, Out, R]
    s_ptr,       # [K]
    
    # Output pointers
    Y_ptr,       # [K, B, S, Out]
    XA_ptr,      # [K, BS, R] - cache for backward
    
    # Dimensions
    K, B, S, In, Out, R,
    
    # Strides for X
    stride_x_b, stride_x_s, stride_x_in,
    
    # Strides for A
    stride_a_k, stride_a_r, stride_a_in,
    
    # Strides for B
    stride_b_k, stride_b_out, stride_b_r,
    
    # Strides for Y
    stride_y_k, stride_y_b, stride_y_s, stride_y_out,
    
    # Strides for XA
    stride_xa_k, stride_xa_bs, stride_xa_r,
    
    # Block sizes
    BLOCK_BS: tl.constexpr,
    BLOCK_IN: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """
    PLoRA forward pass.
    
    Computes Y_k = (X @ A_k.T) @ B_k.T * scale_k for each adapter k.
    Also caches XA = X @ A.T for backward pass.
    """
    pid_k = tl.program_id(0)
    pid_bs = tl.program_id(1)
    pid_out = tl.program_id(2)
    
    bs_offs = pid_bs * BLOCK_BS + tl.arange(0, BLOCK_BS)
    out_offs = pid_out * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    
    BS = B * S
    bs_mask = bs_offs < BS
    out_mask = out_offs < Out
    
    scale = tl.load(s_ptr + pid_k)
    
    # Convert bs to (b, s)
    b_idx = bs_offs // S
    s_idx = bs_offs % S
    
    # === Compute XA = X @ A.T ===
    xa = tl.zeros((BLOCK_BS, BLOCK_R), dtype=tl.float32)
    
    for in_start in range(0, In, BLOCK_IN):
        in_offs = in_start + tl.arange(0, BLOCK_IN)
        in_mask = in_offs < In
        
        # Load X: [BLOCK_BS, BLOCK_IN]
        x_ptrs = (X_ptr +
                  b_idx[:, None] * stride_x_b +
                  s_idx[:, None] * stride_x_s +
                  in_offs[None, :] * stride_x_in)
        x = tl.load(x_ptrs, mask=bs_mask[:, None] & in_mask[None, :], other=0.0)
        
        # Load A: [BLOCK_R, BLOCK_IN]
        a_ptrs = (A_ptr +
                  pid_k * stride_a_k +
                  tl.arange(0, BLOCK_R)[:, None] * stride_a_r +
                  in_offs[None, :] * stride_a_in)
        a = tl.load(a_ptrs, mask=(tl.arange(0, BLOCK_R)[:, None] < R) & in_mask[None, :], other=0.0)
        
        # Accumulate XA
        for i in range(BLOCK_BS):
            for j in range(BLOCK_R):
                xa[i, j] += tl.sum(x[i, :] * a[j, :])
    
    # Store XA for backward
    xa_ptrs = (XA_ptr +
               pid_k * stride_xa_k +
               bs_offs[:, None] * stride_xa_bs +
               tl.arange(0, BLOCK_R)[None, :] * stride_xa_r)
    tl.store(xa_ptrs, xa, mask=bs_mask[:, None] & (tl.arange(0, BLOCK_R)[None, :] < R))
    
    # === Compute Y = XA @ B.T ===
    y = tl.zeros((BLOCK_BS, BLOCK_OUT), dtype=tl.float32)
    
    for r in range(R):
        # Load XA column
        xa_col = xa[:, r]
        
        # Load B row: [BLOCK_OUT]
        b_ptrs = (B_ptr +
                  pid_k * stride_b_k +
                  out_offs * stride_b_out +
                  r * stride_b_r)
        b_row = tl.load(b_ptrs, mask=out_mask, other=0.0)
        
        # Outer product and accumulate
        for i in range(BLOCK_BS):
            for j in range(BLOCK_OUT):
                y[i, j] += xa_col[i] * b_row[j]
    
    # Apply scale
    y = y * scale
    
    # Store Y
    y_ptrs = (Y_ptr +
              pid_k * stride_y_k +
              b_idx[:, None] * stride_y_b +
              s_idx[:, None] * stride_y_s +
              out_offs[None, :] * stride_y_out)
    tl.store(y_ptrs, y, mask=bs_mask[:, None] & out_mask[None, :])


def plora_forward(X, A_stack, B_stack, s_stack, Y, XA):
    """
    PLoRA forward pass.
    
    Args:
        X: [B, S, In]
        A_stack: [K, R, In]
        B_stack: [K, Out, R]
        s_stack: [K]
        Y: [K, B, S, Out] - output buffer
        XA: [K, BS, R] - cache buffer
    """
    B, S, In = X.shape
    K, R, _ = A_stack.shape
    _, Out, _ = B_stack.shape
    BS = B * S
    
    BLOCK_BS = 64
    BLOCK_IN = 128
    BLOCK_OUT = 128
    BLOCK_R = min(16, triton.next_power_of_2(R))
    
    grid = (K, triton.cdiv(BS, BLOCK_BS), triton.cdiv(Out, BLOCK_OUT))
    
    with torch_gpu_device(X.device):
        _plora_forward_kernel[grid](
            X, A_stack, B_stack, s_stack, Y, XA,
            K, B, S, In, Out, R,
            X.stride(0), X.stride(1), X.stride(2),
            A_stack.stride(0), A_stack.stride(1), A_stack.stride(2),
            B_stack.stride(0), B_stack.stride(1), B_stack.stride(2),
            Y.stride(0), Y.stride(1), Y.stride(2), Y.stride(3),
            XA.stride(0), XA.stride(1), XA.stride(2),
            BLOCK_BS=BLOCK_BS,
            BLOCK_IN=BLOCK_IN,
            BLOCK_OUT=BLOCK_OUT,
            BLOCK_R=BLOCK_R,
        )


# ======================== PyTorch Autograd Function ========================

class PackedLoRAFunction(torch.autograd.Function):
    """
    PyTorch autograd function for packed LoRA using PLoRA 4-case strategy.
    """
    
    @staticmethod
    def forward(ctx, X, A_stack, B_stack, s_stack):
        """
        Forward pass for packed LoRA.
        
        Args:
            X: [B, S, In] - input activations
            A_stack: [K, R, In] - stacked LoRA A matrices
            B_stack: [K, Out, R] - stacked LoRA B matrices
            s_stack: [K] - scaling factors
        
        Returns:
            Y: [K, B, S, Out] - outputs for each adapter
        """
        B, S, In = X.shape
        K, R, _ = A_stack.shape
        _, Out, _ = B_stack.shape
        BS = B * S
        
        # Allocate outputs
        Y = torch.zeros(K, B, S, Out, device=X.device, dtype=X.dtype)
        XA = torch.zeros(K, BS, R, device=X.device, dtype=X.dtype)
        
        # Run forward kernel
        plora_forward(X, A_stack, B_stack, s_stack, Y, XA)
        
        # Save for backward
        ctx.save_for_backward(X, A_stack, B_stack, s_stack, XA)
        ctx.K = K
        ctx.B = B
        ctx.S = S
        
        return Y
    
    @staticmethod
    def backward(ctx, grad_Y):
        """
        Backward pass using PLoRA 4-case strategy.
        
        Args:
            grad_Y: [K, B, S, Out] - gradient from upstream
        
        Returns:
            dX, dA, dB, None (gradients for X, A_stack, B_stack, s_stack)
        """
        X, A_stack, B_stack, s_stack, XA = ctx.saved_tensors
        K = ctx.K
        B = ctx.B
        S = ctx.S
        
        _, _, In = X.shape
        _, Out, R = B_stack.shape
        BS = B * S
        
        # Allocate gradient buffers
        dA = torch.zeros_like(A_stack)  # [K, R, In]
        dB = torch.zeros_like(B_stack)  # [K, Out, R]
        dX = torch.zeros_like(X)        # [B, S, In]
        d_XA = torch.zeros(K, BS, R, device=X.device, dtype=X.dtype)
        
        # Reshape grad_Y for kernels
        grad_Y_flat = grad_Y.view(K, BS, Out)
        
        # Case 1: Gradient for LoRA B weight
        # dB = (XA.T @ dY) * scale
        plora_case1_grad_B_weight(XA, grad_Y_flat, s_stack, dB)
        
        # Case 2: Gradient for LoRA B input
        # d_XA = (dY @ B) * scale
        plora_case2_grad_B_input(grad_Y_flat, B_stack, s_stack, d_XA)
        
        # Case 3: Gradient for LoRA A weight
        # dA = X.T @ d_XA
        dA_transposed = torch.zeros(K, In, R, device=X.device, dtype=X.dtype)
        plora_case3_grad_A_weight(X, d_XA, dA_transposed)
        dA.copy_(dA_transposed.transpose(1, 2))  # [K, R, In]
        
        # Case 4: Gradient for LoRA A input
        # dX = d_XA @ A
        plora_case4_grad_A_input(d_XA, A_stack, dX)
        
        return dX, dA, dB, None


# ======================== Public API ========================

def packed_lora_forward_backward(X, A_stack, B_stack, s_stack):
    """
    Public API for packed LoRA forward/backward.
    
    Args:
        X: [B, S, In] - input activations
        A_stack: [K, R, In] - stacked LoRA A matrices
        B_stack: [K, Out, R] - stacked LoRA B matrices
        s_stack: [K] - scaling factors
    
    Returns:
        Y: [K, B, S, Out] - outputs for each adapter
    """
    return PackedLoRAFunction.apply(X, A_stack, B_stack, s_stack)

