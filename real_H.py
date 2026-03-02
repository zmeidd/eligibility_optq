import torch
import torch.nn as nn
import torch.nn.functional as F
def quantize(x, scale, zero, maxq):
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return scale * (q - zero)
def q_conv(conv: nn.Conv2d, num_bits=8):
    assert not conv.bias, "Bias quantization not handled in this function."

    # Original weights
    W = conv.weight.data.clone()  # Shape: (C_out, C_in, K_h, K_w)
    C_out = W.size(0)

    # Flatten weights per filter
    W_flat = W.view(C_out, -1)  # Shape: (C_out, C_in * K_h * K_w)

    # Quantization range
    Qn, Qp = -2**(num_bits - 1), 2**(num_bits - 1) - 1  # [-128, 127] for int8

    # Per-channel (per-filter) symmetric quantization
    scale = W_flat.abs().max(dim=1, keepdim=True).values / Qp  # Shape: (C_out, 1)
    scale[scale == 0] = 1e-8  # Prevent division by zero

    # Quantize
    W_q = torch.round(W_flat / scale).clamp(Qn, Qp).to(torch.int8)

    # Dequantize
    W_deq = (W_q.float() * scale).view_as(W)  # Shape: (C_out, C_in, K_h, K_w)

    return W_deq

# Quantize + dequantize for Linear layer
def q_linear(linear: nn.Linear, num_bits=8):
    W = linear.weight.data.clone()  # Shape: (out_features, in_features)
    Qn, Qp = -2**(num_bits - 1), 2**(num_bits - 1) - 1

    scale = W.abs().max(dim=1, keepdim=True).values / Qp  # Per output neuron
    scale[scale == 0] = 1e-8

    W_q = torch.round(W / scale).clamp(Qn, Qp).to(torch.int8)
    W_deq = (W_q.float() * scale)
    return W_deq


# def H_conv(conv, input_tensor, target_tensor):
    
#     conv.requires_grad = True
#     inp = input_tensor.clone().requires_grad_(True)
#     conv.cuda()
#     target = target_tensor.clone()
#     output = conv(inp.cuda()).requires_grad_(True)

#     loss = F.mse_loss(output, target.cuda())
#     loss.requires_grad = True
#     # Compute first-order gradient w.r.t weights
#     loss.backward()

 

#     # Get weight gradients: shape (C_out, C_in, K_h, K_w)
#     grad = conv.weight.grad
#     print(grad)
#     grad_flat = grad.view(grad.size(0), -1)  # Shape: (C_out, filter_size)

#     # Outer product per filter using einsum
#     H = torch.einsum("oi,oj->oij", grad_flat, grad_flat)  # (C_out, filter_size, filter_size)
#     return H.mean(0)




def H_conv(conv, input_tensor, target_tensor):
    conv = conv.cuda()
    conv.requires_grad = True
    inp = input_tensor.clone().detach().requires_grad_(True).cuda()
    target = target_tensor.clone().detach().cuda()

    output = conv(inp)
    loss = F.mse_loss(output, target)
    loss.backward()

    grad = conv.weight.grad
    grad_flat = grad.view(grad.size(0), -1)
    H = torch.einsum("oi,oj->oij", grad_flat, grad_flat)
    return H.mean(0)

def H_linear(linear, inp, out):
    linear = linear.cuda()
    input_tensor = inp.data.clone().cuda()
    target_tensor = out.data.clone().cuda()

    # Forward + backward
    output = linear(input_tensor)
    loss = F.mse_loss(output, target_tensor)
    loss.backward()

    # Get gradient: shape (out_features, in_features)
    grad = linear.weight.grad  # g

    # Compute g * g^T per output row using einsum
    H = torch.einsum("oi,oj->oij", grad, grad)
    
    return H.mean(0)


import torch
import torch.nn.functional as F

import torch
import torch.nn.functional as F

@torch.no_grad()
def conv2d_gptq_shared_hessian_meanfield_stationary(
    conv: torch.nn.Conv2d,
    x: torch.Tensor,              # [T,B,Cin,H,W] OR [T*B,Cin,H,W]
    s: torch.Tensor,              # [T,B,Cout,Hout,Wout] spikes (for spike-rate)
    lam: float,                   # leak factor λ
    T: int | None = None,         # required if x is 4D [T*B,...]
    center: bool = True,
    return_mean: bool = True,
):
    """
    GPTQ-style shared Hessian H (F,F) for Conv2d using stationary mean-field reset.

    Steps:
      p = mean spike rate over (t,b,o,h,w)
      rho = lam*(1-p)
      trace_t = X_t + rho*trace_{t-1}   (X_t are unfolded patches)
      H = Σ_t trace_t^T trace_t

    Returns:
      H:   [F,F] where F = Cin*Kh*Kw
      rho: scalar float tensor
      p:   scalar float tensor
    """
    # ---- reshape x to [T,B,Cin,H,W] if needed ----
    if x.dim() == 5:
        T_, B, Cin, Hin, Win = x.shape
        if T is not None and T != T_:
            raise ValueError(f"T mismatch: got T={T}, x has T={T_}")
        T = T_
    elif x.dim() == 4:
        if T is None:
            raise ValueError("Must provide T if x is 4D [T*B,C,H,W]")
        TB, Cin, Hin, Win = x.shape
        if TB % T != 0:
            raise ValueError(f"TB ({TB}) must be divisible by T ({T})")
        B = TB // T
        x = x.view(T, B, Cin, Hin, Win)
    else:
        raise ValueError("x must be 4D or 5D")

    if s.dim() != 5:
        raise ValueError("s must be [T,B,Cout,Hout,Wout]")
    if s.shape[0] != T or s.shape[1] != B:
        raise ValueError(f"s must match T,B of x. x: {x.shape}, s: {s.shape}")

    device = x.device
    dtype = x.dtype

    # ---- 1) shared stationary spike rate ----
    p = s.float().mean()                  # scalar
    rho = lam * (1.0 - p)                 # scalar
    rho_clamped = float(rho.clamp(0, 1).item())

    # ---- 2) unfold patches per timestep ----
    Kh, Kw = conv.kernel_size
    stride = conv.stride
    padding = conv.padding
    dilation = conv.dilation

    X_list = []
    for t in range(T):
        xt = x[t]  # [B,Cin,H,W]
        patches = F.unfold(
            xt, kernel_size=(Kh, Kw),
            dilation=dilation, padding=padding, stride=stride
        )  # [B, F, L]
        patches = patches.transpose(1, 2).reshape(-1, Cin * Kh * Kw)  # [N,F]
        if center:
            patches = patches - patches.mean(dim=0, keepdim=True)
        X_list.append(patches)

    X = torch.stack(X_list, dim=0)  # [T,N,F]
    _, N, Fdim = X.shape

    # ---- 3) EMA trace + shared Hessian ----
    H = torch.zeros((Fdim, Fdim), device=device, dtype=torch.float32)
    trace = torch.zeros((N, Fdim), device=device, dtype=dtype)

    for t in range(T):
        trace = X[t] + rho_clamped * trace
        H += (trace.transpose(0, 1) @ trace).float()

    if return_mean:
        H /= float(T * N)

    return H, rho, p





