"""Pure-PyTorch CPU fallbacks for the CUDA-only pointnet2_ops used by this repo.

Import and call `patch()` *before* importing models_PointSea.*; the model modules
bind these functions at import time.  This is intended for CPU smoke tests and
checkpoint evaluation when no GPU is available, not for fast training.
"""
import torch


def furthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Iterative FPS, xyz [B,N,3] -> indices int32 [B,npoint]."""
    if xyz.dim() != 3 or xyz.size(-1) != 3:
        raise ValueError(f"xyz must be [B,N,3], got {tuple(xyz.shape)}")
    b, n, _ = xyz.shape
    if npoint > n:
        raise ValueError(f"npoint={npoint} > N={n}")
    device = xyz.device
    centroids = torch.zeros(b, npoint, dtype=torch.long, device=device)
    distance = torch.full((b, n), 1e10, dtype=xyz.dtype, device=device)
    farthest = torch.zeros(b, dtype=torch.long, device=device)
    batch_idx = torch.arange(b, device=device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_idx, farthest].unsqueeze(1)  # [B,1,3]
        dist = ((xyz - centroid) ** 2).sum(-1)             # [B,N]
        distance = torch.minimum(distance, dist)
        farthest = distance.max(dim=-1)[1]
    return centroids.to(torch.int32)


def gather_operation(features: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """features [B,C,N], idx [B,M] -> [B,C,M]."""
    if features.dim() != 3 or idx.dim() != 2:
        raise ValueError("features must be [B,C,N] and idx [B,M]")
    idx = idx.long()
    if idx.size(0) != features.size(0):
        raise ValueError("batch mismatch")
    return torch.gather(features, 2, idx.unsqueeze(1).expand(-1, features.size(1), -1))


def grouping_operation(features: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """features [B,C,N], idx [B,M,K] -> [B,C,M,K]."""
    if features.dim() != 3 or idx.dim() != 3:
        raise ValueError("features must be [B,C,N] and idx [B,M,K]")
    b, c, n = features.shape
    idx = idx.long()
    flat = idx.reshape(b, -1)
    out = torch.gather(features, 2, flat.unsqueeze(1).expand(-1, c, -1))
    return out.reshape(b, c, idx.size(1), idx.size(2))


def patch():
    import pointnet2_ops.pointnet2_utils as u
    u.furthest_point_sample = furthest_point_sample
    u.gather_operation = gather_operation
    u.grouping_operation = grouping_operation
    # Some modules imported the names directly; patch them too if present.
    try:
        import models_PointSea.model_utils as mu
        mu.furthest_point_sample = furthest_point_sample
        mu.gather_operation = gather_operation
        mu.grouping_operation = grouping_operation
    except Exception:
        pass
    return u
