import torch
from ..._triton import tl, triton
from torch.library import triton_op, wrap_triton

from ...utils import ensure_contiguous
from .....geometry import compute_distances
from .....utils import sum_per_graph


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 64}, num_warps=2),
        triton.Config({"BLOCK": 128}, num_warps=4),
        triton.Config({"BLOCK": 256}, num_warps=4),
        triton.Config({"BLOCK": 512}, num_warps=8),
        triton.Config({"BLOCK": 1024}, num_warps=8),
    ],
    key=[],
)
@triton.jit
def exp_repulsion_edge_fwd_kernel(
    pos_ptr,  # *fp16/fp32, [N,3]
    index_mapping_ptr,  # *i32,       [2, E]
    alpha_ptr,  # *fp16/fp32, [E]
    r_0_ptr,  # *fp16/fp32, [E]
    eedge_ptr,  # *fp32,      [E]
    E,
    eps: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Compute per-edge repulsion energy from atomic positions and types."""
    pid = tl.program_id(0)
    blk_idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = blk_idx < E

    off_i = blk_idx
    off_j = blk_idx + E
    i = tl.load(index_mapping_ptr + off_i, mask=mask, other=0).to(
        tl.int32
    )  # FIXME: indeces are int64 do we want them in int32?
    j = tl.load(index_mapping_ptr + off_j, mask=mask, other=0).to(tl.int32)

    alpha = tl.load(alpha_ptr + blk_idx, mask=mask, other=0.0).to(tl.float32)
    r_0 = tl.load(r_0_ptr + blk_idx, mask=mask, other=0.0).to(tl.float32)

    # positions
    i3 = i * 3
    j3 = j * 3
    xi0 = tl.load(pos_ptr + i3 + 0, mask=mask, other=0.0).to(tl.float32)
    xi1 = tl.load(pos_ptr + i3 + 1, mask=mask, other=0.0).to(tl.float32)
    xi2 = tl.load(pos_ptr + i3 + 2, mask=mask, other=0.0).to(tl.float32)
    xj0 = tl.load(pos_ptr + j3 + 0, mask=mask, other=0.0).to(tl.float32)
    xj1 = tl.load(pos_ptr + j3 + 1, mask=mask, other=0.0).to(tl.float32)
    xj2 = tl.load(pos_ptr + j3 + 2, mask=mask, other=0.0).to(tl.float32)

    dx0 = xi0 - xj0
    dx1 = xi1 - xj1
    dx2 = xi2 - xj2

    r2 = dx0 * dx0 + dx1 * dx1 + dx2 * dx2
    r = r2.sqrt().clamp_min(eps)  # avoid div by zero
    inv_alpha = alpha.clamp_min(eps).reciprocal()  # avoid div by zero
    inv_r_0 = r_0.clamp_min(eps).reciprocal()  # avoid div by zero
    exp_term = tl.exp( alpha * (1 - r * inv_r_0 ))

    e = 6.0 * inv_alpha * exp_term
    tl.store(eedge_ptr + blk_idx, e, mask=mask)

@triton_op("mlcg_kernels::flash_exp_repulsion", mutates_args={})
@ensure_contiguous
def flash_exp_repulsion(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    alpha: torch.Tensor,
    r_0: torch.Tensor,
    num_graphs: int,
    eps: float = 1e-12,
) -> torch.Tensor:
    r"""Compute repulsion energy per graph using a Triton fused energy kernel.

    The repulsion energy for each pair of atoms i,j is given by:

    $$ E_{ij} = \frac{6}{\alpha_{t_i t_j}} \exp\left[\alpha_{t_i t_j}\left(1 - \frac{r_{ij}}{r_{0,t_i t_j}}\right)\right] $$
    where $t_i$ is the atom type of atom i, $\alpha_{t_i t_j}$ and $r_{0, t_i t_j}$ are repulsion parameters,
    and $r_{ij}$ is the distance between atoms i and j.

    The total energy per graph is the sum over all pairs in that graph.
    """
    E = index_mapping.shape[1]

    eedge = torch.empty(
        (E,), device=pos.device, dtype=torch.float32
    ).contiguous()
    if not (alpha.ndim == 1) and not (r_0.ndim == 1):
        interaction_types = tuple(
            atom_types[index_mapping[ii]] for ii in range(2)
        )
        alpha = alpha[interaction_types]
        r_0 = r_0[interaction_types]

    wrap_triton(exp_repulsion_edge_fwd_kernel)[
        lambda meta: (triton.cdiv(E, meta["BLOCK"]),)
    ](
        pos,
        index_mapping,
        alpha,
        r_0,
        eedge,
        E=E,
        eps=eps,
    )

    return sum_per_graph(eedge, mapping_batch, num_graphs)

def setup_context_flash_exp_repulsion(ctx, inputs, output):
    # Save for backward (only what we need for grad w.r.t pos)
    (
        pos,
        atom_types,
        index_mapping,
        mapping_batch,
        alpha,
        r_0,
        num_graphs,
        eps,
    ) = inputs
    ctx.save_for_backward(pos, atom_types, index_mapping, mapping_batch, alpha, r_0)
    ctx.num_graphs = num_graphs
    ctx.eps = eps

def backward_flash_exp_repulsion(ctx, grad_y):
    (
        pos,
        atom_types,
        index_mapping,
        mapping_batch,
        alpha,
        r_0,
    ) = ctx.saved_tensors

    grad_pos = None

    if ctx.needs_input_grad[0]:
        grad_pos = exp_repulsion_pos_bwd(
            pos,
            atom_types,
            index_mapping,
            mapping_batch,
            alpha,
            r_0,
            grad_y,
            ctx.num_graphs,
            ctx.eps,
        )

    return grad_pos, None, None, None, None, None, None, None


flash_exp_repulsion.register_autograd(
    backward_flash_exp_repulsion,
    setup_context=setup_context_flash_exp_repulsion,
)

@flash_exp_repulsion.register_kernel("cpu")
def cpu_flash_exp_repulsion(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    alpha: torch.Tensor,
    r_0: torch.Tensor,
    num_graphs: int,
    eps: float = 1e-12,
) -> torch.Tensor:
    """CPU reference implementation for repulsion energy aggregation."""
    if not (alpha.ndim == 1) and not (r_0.ndim == 1):
        interaction_types = tuple(
            atom_types[index_mapping[ii]] for ii in range(2)
        )
        alpha = alpha[interaction_types]
        r_0 = r_0[interaction_types]

    distances = compute_distances(pos, index_mapping)
    special = torch.exp( alpha * (1 - distances * (1.0 / r_0)) )
    y_edge = 6.0 * (1.0 / alpha) * special
    return sum_per_graph(y_edge, mapping_batch, num_graphs)

@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 64}, num_warps=2),
        triton.Config({"BLOCK": 128}, num_warps=4),
        triton.Config({"BLOCK": 256}, num_warps=4),
        triton.Config({"BLOCK": 512}, num_warps=8),
        triton.Config({"BLOCK": 1024}, num_warps=8),
    ],
    key=[],
    reset_to_zero=["grad_pos_ptr"],
)
@triton.jit
def exp_repulsion_pos_bwd_kernel(
    pos_ptr,  # *fp16/fp32, [N,3] (read)
    index_mapping_ptr,  # *i32,       [2,E]
    mapping_batch_ptr,  # *i32/i64,   [E]
    alpha_ptr,  # *fp16/fp32, [E]
    r_0_ptr,  # *fp16/fp32, [E]
    grad_y_ptr,  # *fp32,      [B]
    grad_pos_ptr,  # *fp32,      [N,3] (atomic add)
    E,
    B,
    eps: tl.constexpr,
    BATCH_DTYPE: tl.constexpr,  # 32 or 64
    BLOCK: tl.constexpr,
):
    """Compute gradients of repulsion energy with respect to atomic positions."""
    pid = tl.program_id(0)
    blk_idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = blk_idx < E

    off_i = blk_idx
    off_j = blk_idx + E
    i = tl.load(index_mapping_ptr + off_i, mask=mask, other=0).to(
        tl.int32
    )  # FIXME: indeces are int64 do we want them in int32?
    j = tl.load(index_mapping_ptr + off_j, mask=mask, other=0).to(tl.int32)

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

    alpha = tl.load(alpha_ptr + blk_idx, mask=mask, other=0.0).to(tl.float32)
    r_0 = tl.load(r_0_ptr + blk_idx, mask=mask, other=0.0).to(tl.float32)

    # positions
    i3 = i * 3
    j3 = j * 3
    xi = tl.load(pos_ptr + i3 + 0, mask=mask, other=0.0).to(tl.float32)
    yi = tl.load(pos_ptr + i3 + 1, mask=mask, other=0.0).to(tl.float32)
    zi = tl.load(pos_ptr + i3 + 2, mask=mask, other=0.0).to(tl.float32)
    xj = tl.load(pos_ptr + j3 + 0, mask=mask, other=0.0).to(tl.float32)
    yj = tl.load(pos_ptr + j3 + 1, mask=mask, other=0.0).to(tl.float32)
    zj = tl.load(pos_ptr + j3 + 2, mask=mask, other=0.0).to(tl.float32)

    dx = xi - xj
    dy = yi - yj
    dz = zi - zj

    r2 = dx * dx + dy * dy + dz * dz
    r = r2.sqrt().clamp_min(eps)  # avoid div by zero
    inv_r_0 = r_0.clamp_min(eps).reciprocal()  # avoid div by zero
    inv_r_0_r = (r * r_0).clamp_min(eps).reciprocal()  # avoid div by zero
    
    exp_term = -6 * gy * inv_r_0_r * tl.exp( alpha * (1 - r * inv_r_0 ))
    
    gx = exp_term * dx 
    gy = exp_term * dy
    gz = exp_term * dz

    # atomic add to grad_pos for i and j
    tl.atomic_add(grad_pos_ptr + i3 + 0, gx, mask=mask)
    tl.atomic_add(grad_pos_ptr + i3 + 1, gy, mask=mask)
    tl.atomic_add(grad_pos_ptr + i3 + 2, gz, mask=mask)

    tl.atomic_add(grad_pos_ptr + j3 + 0, -gx, mask=mask)
    tl.atomic_add(grad_pos_ptr + j3 + 1, -gy, mask=mask)
    tl.atomic_add(grad_pos_ptr + j3 + 2, -gz, mask=mask)

@triton_op("mlcg_kernels::exp_repulsion_pos_bwd", mutates_args={})
@ensure_contiguous
def exp_repulsion_pos_bwd(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    alpha: torch.Tensor,
    r_0: torch.Tensor,
    grad_y: torch.Tensor,
    num_graphs: int,
    eps: float = 1e-12,
) -> torch.Tensor:
    r"""Compute position gradients for repulsion energy using Triton.

    The gradient with respect to position is:

    $$ \frac{\partial E_{ij}}{\partial \mathbf{r}_i} = -\frac{6}{r_0} \exp\left[\alpha\left(1 - \frac{r_{ij}}{r_0}\right)\right] \frac{\mathbf{r}_i - \mathbf{r}_j}{r_{ij}} $$    """
    grad_pos = torch.zeros_like(pos).contiguous()

    E = index_mapping.shape[1]

    if not (alpha.ndim == 1) and not (r_0.ndim == 1):
        interaction_types = tuple(
            atom_types[index_mapping[ii]] for ii in range(2)
        )
        alpha = alpha[interaction_types]
        r_0 = r_0[interaction_types]

    wrap_triton(exp_repulsion_pos_bwd_kernel)[
        lambda meta: (triton.cdiv(E, meta["BLOCK"]),)
    ](
        pos,
        index_mapping,
        mapping_batch,
        alpha,
        r_0,
        grad_y,
        grad_pos,
        E=E,
        B=num_graphs,
        eps=eps,
        BATCH_DTYPE=32 if mapping_batch.dtype == torch.int32 else 64,
    )
    return grad_pos

@exp_repulsion_pos_bwd.register_kernel("cpu")
def cpu_exp_repulsion_pos_bwd(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    alpha: torch.Tensor,
    r_0: torch.Tensor,
    grad_y: torch.Tensor,
    num_graphs: int,
    eps: float = 1e-12,
) -> torch.Tensor:
    """CPU reference backward implementation for repulsion position gradients."""
    grad_pos = torch.zeros_like(pos)

    if not (alpha.ndim == 1) and not (r_0.ndim == 1):
        interaction_types = tuple(
            atom_types[index_mapping[ii]] for ii in range(2)
        )
        alpha = alpha[interaction_types]
        r_0 = r_0[interaction_types]

    i = index_mapping[0].long()
    j = index_mapping[1].long()
    b = mapping_batch.long()

    dx = pos[i] - pos[j]  # [E, 3]
    r = torch.norm(dx, dim=1).clamp_min(eps)  # [E]
    inv_r_0_r = 1.0 / (r * r_0)  # [E]
    inv_r_0 = 1.0 / r_0
    exp_term = -6 * grad_y[b] * inv_r_0_r * torch.exp(alpha * (1 - r * inv_r_0)) 

    g = exp_term.unsqueeze(-1) * dx  # [E, 3]

    grad_pos.index_add_(0, i, g)
    grad_pos.index_add_(0, j, -g)

    return grad_pos
