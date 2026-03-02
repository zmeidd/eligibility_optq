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

@torch.no_grad()
def conv2d_gptq_hessian_meanfield_stationary(
    conv: torch.nn.Conv2d,
    x_seq: torch.Tensor,          # [T, B, Cin, H, W]
    s_seq: torch.Tensor,          # [T, B, Cout, Hout, Wout] spikes AFTER the LIF for this conv's output channels
    lam: float,                   # leak factor λ
    center: bool = True,          # center patches like GPTQ often does (optional)
    return_mean: bool = True,     # average over samples (optional scaling)
):
    """
    Stationary mean-field reset (ρ_o = λ(1-p_o)) + GPTQ-style Hessian:
        H_o ≈ Σ_{t,n} x_eff(t,n,o) x_eff(t,n,o)^T

    Returns:
        H: [Cout, F, F] where F = Cin*Kh*Kw
    """
    assert x_seq.dim() == 5, "x_seq must be [T,B,Cin,H,W]"
    assert s_seq.dim() == 5, "s_seq must be [T,B,Cout,Hout,Wout]"
    T, B, Cin, Hin, Win = x_seq.shape
    Cout = conv.out_channels
    assert s_seq.shape[0] == T and s_seq.shape[1] == B and s_seq.shape[2] == Cout

    # ---- 1) spike rate per output channel (stationary) ----
    p = s_seq.float().mean(dim=(0, 1, 3, 4))  # [Cout]
    rho = lam * (1.0 - p)                     # [Cout], in [0,1] typically

    # ---- 2) unfold each time-step into patches: X_t = [N, F] ----
    Kh, Kw = conv.kernel_size
    stride = conv.stride
    padding = conv.padding
    dilation = conv.dilation

    X_list = []
    for t in range(T):
        xt = x_seq[t]  # [B,Cin,H,W]
        # Unfold -> [B, F, L], where L = Hout*Wout
        patches = F.unfold(xt, kernel_size=(Kh, Kw), dilation=dilation, padding=padding, stride=stride)
        # -> [B*L, F]
        patches = patches.transpose(1, 2).reshape(-1, Cin * Kh * Kw)
        if center:
            patches = patches - patches.mean(dim=0, keepdim=True)
        X_list.append(patches)

    # Stack time: [T, N, F]
    X = torch.stack(X_list, dim=0)
    T, N, Fdim = X.shape

    # ---- 3) build effective patches per output channel via EMA trace ----
    # x_eff[t] = X[t] + rho*X[t-1] + rho^2*X[t-2] + ...
    # We do this per o because rho is per output channel.
    H = torch.zeros((Cout, Fdim, Fdim), device=X.device, dtype=torch.float32)

    for o in range(Cout):
        r = float(rho[o].clamp(0, 1).item())
        trace = torch.zeros((N, Fdim), device=X.device, dtype=X.dtype)
        for t in range(T):
            trace = X[t] + r * trace      # EMA trace
            # accumulate Hessian
            # H_o += trace^T trace  (but trace is [N,F], so trace.T @ trace is [F,F]
            H[o] += (trace.transpose(0, 1) @ trace).float()

    if return_mean:
        # normalize by number of patch samples accumulated (T*N)
        H = H / float(T * N)

    return H, rho, p





