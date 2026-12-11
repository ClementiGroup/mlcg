import torch
from ..._triton import tl, triton
from torch.library import triton_op, wrap_triton

from ...utils import ensure_contiguous
from .....geometry import compute_angles_cos


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 64}, num_warps=2),
        triton.Config({"BLOCK": 128}, num_warps=4),
        triton.Config({"BLOCK": 256}, num_warps=4),
        triton.Config({"BLOCK": 512}, num_warps=8),
        triton.Config({"BLOCK": 1024}, num_warps=8),
    ],
    key=["N_DEGS"],
)
@triton.jit
def quartic_angles_edge_fwd_kernel(
    pos_ptr,  # *fp16/fp32, [N,3]
    index_mapping_ptr,  # *i32,       [3,E]
    ks_ptr,
    v0_ptr,  # *fp16/fp32, [T,T]
    eedge_ptr,  # *fp32,      [E]
    E,
    N_DEGS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    blk_idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = blk_idx < E

    off_i = blk_idx
    off_j = blk_idx + E
    off_k = blk_idx + 2 * E

    i = tl.load(index_mapping_ptr + off_i, mask=mask, other=0).to(tl.int32)
    j = tl.load(index_mapping_ptr + off_j, mask=mask, other=0).to(tl.int32)
    k = tl.load(index_mapping_ptr + off_k, mask=mask, other=0).to(tl.int32)

    # positions
    i3 = i * 3
    j3 = j * 3
    k3 = k * 3

    xi = tl.load(pos_ptr + i3 + 0, mask=mask, other=0.0).to(tl.float32)
    yi = tl.load(pos_ptr + i3 + 1, mask=mask, other=0.0).to(tl.float32)
    zi = tl.load(pos_ptr + i3 + 2, mask=mask, other=0.0).to(tl.float32)

    xj = tl.load(pos_ptr + j3 + 0, mask=mask, other=0.0).to(tl.float32)
    yj = tl.load(pos_ptr + j3 + 1, mask=mask, other=0.0).to(tl.float32)
    zj = tl.load(pos_ptr + j3 + 2, mask=mask, other=0.0).to(tl.float32)

    xk = tl.load(pos_ptr + k3 + 0, mask=mask, other=0.0).to(tl.float32)
    yk = tl.load(pos_ptr + k3 + 1, mask=mask, other=0.0).to(tl.float32)
    zk = tl.load(pos_ptr + k3 + 2, mask=mask, other=0.0).to(tl.float32)

    dijx = xi - xj
    dijy = yi - yj
    dijz = zi - zj

    dkjx = xk - xj
    dkjy = yk - yj
    dkjz = zk - zj

    # norms
    a2 = dijx * dijx + dijy * dijy + dijz * dijz
    b2 = dkjx * dkjx + dkjy * dkjy + dkjz * dkjz
    A = tl.sqrt(a2)
    B = tl.sqrt(b2)

    invAB = 1.0 / tl.maximum(A * B, 1e-12)
    dot = dijx * dkjx + dijy * dkjy + dijz * dkjz
    cosang = dot * invAB

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for d in tl.static_range(N_DEGS):
        n = N_DEGS - d  # N, N-1, ..., 1
        k_n = tl.load(ks_ptr + (n - 1) * E + blk_idx, mask=mask, other=0.0).to(
            tl.float32
        )
        acc = (acc + k_n) * cosang

    v0 = tl.load(v0_ptr + blk_idx, mask=mask, other=0.0).to(tl.float32)
    tl.store(eedge_ptr + blk_idx, acc + v0, mask=mask)


@triton_op("mlcg_kernels::flash_quartic_angles", mutates_args={})
@ensure_contiguous
def flash_quartic_angles(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    ks: torch.Tensor,  # [N_DEGS, T, T, T] (QuarticAngles.ks) or already [N_DEGS, E]
    v_0: torch.Tensor,  # [T, T, T] (QuarticAngles.v_0) or already [E]
    num_graphs: int,
) -> torch.Tensor:
    E = index_mapping.shape[1]
    n_degs = ks.shape[0]
    eedge = torch.empty((E,), device=pos.device, dtype=torch.float32)
    y = torch.zeros((num_graphs,), device=pos.device, dtype=torch.float32)

    if v_0.ndim != 1:  # type tables -> per-angle params
        types = tuple(atom_types[index_mapping[ii]] for ii in range(3))
        ks = ks[(slice(None),) + types]  # [N_DEGS, E]
        v_0 = v_0[types]  # [E]
    ks = ks.to(torch.float32).contiguous()
    v_0 = v_0.to(torch.float32).contiguous()

    wrap_triton(quartic_angles_edge_fwd_kernel)[
        lambda meta: (triton.cdiv(E, meta["BLOCK"]),)
    ](pos, index_mapping, ks, v_0, eedge, E=E, N_DEGS=n_degs)
    return y.index_add_(0, mapping_batch, eedge)


def setup_context_flash_quartic_angles(ctx, inputs, output):
    # Save for backward (only what we need for grad w.r.t pos)
    (
        pos,
        atom_types,
        index_mapping,
        mapping_batch,
        ks,
        v_0,
        num_graphs,
    ) = inputs
    ctx.save_for_backward(
        pos, atom_types, index_mapping, mapping_batch, ks, v_0
    )
    ctx.num_graphs = num_graphs


def backward_flash_quartic_angles(ctx, grad_y):
    (
        pos,
        atom_types,
        index_mapping,
        mapping_batch,
        ks,
        v_0,
    ) = ctx.saved_tensors

    grad_pos = None
    if ctx.needs_input_grad[0]:
        grad_pos = quartic_angles_pos_bwd(
            pos,
            atom_types,
            index_mapping,
            mapping_batch,
            ks,
            v_0,
            grad_y,
            ctx.num_graphs,
        )
    # Return gradients for each forward input
    return grad_pos, None, None, None, None, None, None


flash_quartic_angles.register_autograd(
    backward_flash_quartic_angles,
    setup_context=setup_context_flash_quartic_angles,
)


@flash_quartic_angles.register_kernel("cpu")
def cpu_flash_quartic_angles(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    ks: torch.Tensor,
    v_0: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    if not (v_0.ndim == 1):
        interaction_types = tuple(
            atom_types[index_mapping[ii]] for ii in range(3)
        )
        ks = ks[
            (slice(None),) + interaction_types
        ]  # [N_DEGS,T,T,T] -> [N_DEGS,E]
        v_0 = v_0[interaction_types]
    cosang = compute_angles_cos(pos, index_mapping)
    ks = ks.to(cosang.dtype)
    v_0 = v_0.to(cosang.dtype)

    ey = torch.zeros_like(cosang)
    for ii in range(ks.shape[0], 0, -1):
        ey = (ey + ks[ii - 1]) * cosang
    ey = ey + v_0

    y = torch.zeros((num_graphs,), device=pos.device, dtype=pos.dtype)
    return y.index_add_(0, mapping_batch, ey)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 64}, num_warps=2),
        triton.Config({"BLOCK": 128}, num_warps=4),
        triton.Config({"BLOCK": 256}, num_warps=4),
        triton.Config({"BLOCK": 512}, num_warps=8),
        triton.Config({"BLOCK": 1024}, num_warps=8),
    ],
    key=["N_DEGS"],
    reset_to_zero=["grad_pos_ptr"],
)
@triton.jit
def quartic_angles_pos_bwd_kernel(
    pos_ptr,  # *fp16/fp32, [N,3] (read)
    index_mapping_ptr,  # *i32,       [3,E]
    mapping_batch_ptr,  # *i32/i64,   [E]
    ks_ptr,
    grad_y_ptr,  # *fp32,      [B]
    grad_pos_ptr,  # *fp32,      [N,3] (atomic add)
    E,
    B,
    N_DEGS: tl.constexpr,
    BATCH_DTYPE: tl.constexpr,  # 32 or 64
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    blk_idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = blk_idx < E

    off_i = blk_idx
    off_j = blk_idx + E
    off_k = blk_idx + 2 * E

    i = tl.load(index_mapping_ptr + off_i, mask=mask, other=0).to(tl.int32)
    j = tl.load(index_mapping_ptr + off_j, mask=mask, other=0).to(tl.int32)
    k = tl.load(index_mapping_ptr + off_k, mask=mask, other=0).to(tl.int32)

    # grad multiplier per edge from upstream grad_y[batch]
    if BATCH_DTYPE == 32:
        b = tl.load(mapping_batch_ptr + blk_idx, mask=mask, other=0).to(
            tl.int32
        )
    else:
        b = tl.load(mapping_batch_ptr + blk_idx, mask=mask, other=0).to(
            tl.int64
        )
    gy = tl.load(grad_y_ptr + b, mask=mask & (b >= 0) & (b < B), other=0.0).to(
        tl.float32
    )

    # positions
    i3 = i * 3
    j3 = j * 3
    k3 = k * 3

    xi = tl.load(pos_ptr + i3 + 0, mask=mask, other=0.0).to(tl.float32)
    yi = tl.load(pos_ptr + i3 + 1, mask=mask, other=0.0).to(tl.float32)
    zi = tl.load(pos_ptr + i3 + 2, mask=mask, other=0.0).to(tl.float32)

    xj = tl.load(pos_ptr + j3 + 0, mask=mask, other=0.0).to(tl.float32)
    yj = tl.load(pos_ptr + j3 + 1, mask=mask, other=0.0).to(tl.float32)
    zj = tl.load(pos_ptr + j3 + 2, mask=mask, other=0.0).to(tl.float32)

    xk = tl.load(pos_ptr + k3 + 0, mask=mask, other=0.0).to(tl.float32)
    yk = tl.load(pos_ptr + k3 + 1, mask=mask, other=0.0).to(tl.float32)
    zk = tl.load(pos_ptr + k3 + 2, mask=mask, other=0.0).to(tl.float32)

    dijx = xi - xj
    dijy = yi - yj
    dijz = zi - zj

    dkjx = xk - xj
    dkjy = yk - yj
    dkjz = zk - zj

    # norms
    a2 = dijx * dijx + dijy * dijy + dijz * dijz
    b2 = dkjx * dkjx + dkjy * dkjy + dkjz * dkjz
    A = tl.sqrt(a2)
    Bn = tl.sqrt(b2)

    invAB = tl.maximum(A * Bn, 1e-12).reciprocal()
    invA2 = tl.maximum(a2, 1e-12).reciprocal()
    invB2 = tl.maximum(b2, 1e-12).reciprocal()
    cosang = (dijx * dkjx + dijy * dkjy + dijz * dkjz) * invAB

    # dV/dc = sum_n n k_n c^(n-1)
    de = tl.zeros([BLOCK], dtype=tl.float32)
    for d in tl.static_range(N_DEGS):
        n = N_DEGS - d
        k_n = tl.load(ks_ptr + (n - 1) * E + blk_idx, mask=mask, other=0.0).to(
            tl.float32
        )
        de = de * cosang + n * k_n

    # dc/da = b/(AB) - c a/A^2
    dcax = dkjx * invAB - cosang * dijx * invA2
    dcay = dkjy * invAB - cosang * dijy * invA2
    dcaz = dkjz * invAB - cosang * dijz * invA2

    # dc/db = a/(AB) - c b/B^2
    dcbx = dijx * invAB - cosang * dkjx * invB2
    dcby = dijy * invAB - cosang * dkjy * invB2
    dcbz = dijz * invAB - cosang * dkjz * invB2

    s = gy * de
    gxi = s * dcax
    gyi = s * dcay
    gzi = s * dcaz
    gxk = s * dcbx
    gyk = s * dcby
    gzk = s * dcbz
    gxj = -(gxi + gxk)
    gyj = -(gyi + gyk)
    gzj = -(gzi + gzk)

    tl.atomic_add(grad_pos_ptr + i3 + 0, gxi, mask=mask)
    tl.atomic_add(grad_pos_ptr + i3 + 1, gyi, mask=mask)
    tl.atomic_add(grad_pos_ptr + i3 + 2, gzi, mask=mask)
    tl.atomic_add(grad_pos_ptr + j3 + 0, gxj, mask=mask)
    tl.atomic_add(grad_pos_ptr + j3 + 1, gyj, mask=mask)
    tl.atomic_add(grad_pos_ptr + j3 + 2, gzj, mask=mask)
    tl.atomic_add(grad_pos_ptr + k3 + 0, gxk, mask=mask)
    tl.atomic_add(grad_pos_ptr + k3 + 1, gyk, mask=mask)
    tl.atomic_add(grad_pos_ptr + k3 + 2, gzk, mask=mask)


@triton_op("mlcg_kernels::quartic_angles_pos_bwd", mutates_args={})
@ensure_contiguous
def quartic_angles_pos_bwd(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    ks: torch.Tensor,
    v_0: torch.Tensor,
    grad_y: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:

    grad_pos = torch.zeros(
        (pos.shape[0], 3), device=pos.device, dtype=torch.float32
    ).contiguous()
    E = index_mapping.shape[1]

    if not (v_0.ndim == 1):
        interaction_types = tuple(
            atom_types[index_mapping[ii]] for ii in range(3)
        )
        ks = ks[(slice(None),) + interaction_types].contiguous()  # [N_DEGS,E]
        v_0 = v_0[interaction_types].contiguous()
    ks = ks.to(torch.float32).contiguous()

    wrap_triton(quartic_angles_pos_bwd_kernel)[
        lambda meta: (triton.cdiv(E, meta["BLOCK"]),)
    ](
        pos,
        index_mapping,
        mapping_batch,
        ks,
        v_0,
        grad_y,
        grad_pos,
        E=E,
        B=num_graphs,
        BATCH_DTYPE=32 if mapping_batch.dtype == torch.int32 else 64,
    )

    return grad_pos


@quartic_angles_pos_bwd.register_kernel("cpu")
def cpu_bwd_flash_quartic_angles(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    ks: torch.Tensor,
    v_0: torch.Tensor,
    grad_y: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    grad_pos = torch.zeros_like(pos)
    i_idx = index_mapping[0]
    j_idx = index_mapping[1]
    k_idx = index_mapping[2]

    dij = pos[i_idx] - pos[j_idx]
    dkj = pos[k_idx] - pos[j_idx]

    a2 = (dij * dij).sum(dim=1)
    b2 = (dkj * dkj).sum(dim=1)
    invAB = (a2.sqrt() * b2.sqrt()).clamp_min(1e-12).reciprocal()
    invA2 = a2.clamp_min(1e-12).reciprocal()
    invB2 = b2.clamp_min(1e-12).reciprocal()
    dot = (dij * dkj).sum(dim=1)
    cosang = dot * invAB

    # per-angle coefficients: [N_DEGS, T, T, T] -> [N_DEGS, E]
    if not (v_0.ndim == 1):
        interaction_types = tuple(
            atom_types[index_mapping[ii]] for ii in range(3)
        )
        ks = ks[(slice(None),) + interaction_types]
    ks = ks.to(cosang.dtype)

    # dV/dc = sum_n n k_n c^(n-1), Horner over n = N..1
    de = torch.zeros_like(cosang)
    for n in range(ks.shape[0], 0, -1):
        de = de * cosang + n * ks[n - 1]

    # dc/da = b/(AB) - c a/A^2
    dca = dkj * invAB.unsqueeze(1) - dij * (cosang * invA2).unsqueeze(1)

    # dc/db = a/(AB) - c b/B^2
    dcb = dij * invAB.unsqueeze(1) - dkj * (cosang * invB2).unsqueeze(1)

    # chain rule: gy * dV/dc * dc/dr
    s = (grad_y[mapping_batch].to(cosang.dtype) * de).unsqueeze(1)  # [E,1]
    gi = s * dca
    gk = s * dcb
    gj = -(gi + gk)

    grad_pos.index_add_(0, i_idx, gi)
    grad_pos.index_add_(0, j_idx, gj)
    grad_pos.index_add_(0, k_idx, gk)
    return grad_pos
