import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.parallel
import torch.utils.data
from pointnet2_ops.pointnet2_utils import gather_operation as gather_points
from models_PointSea.model_utils import *
from pytorch3d.ops import knn_points
from torchvision.models import resnet18, ResNet18_Weights
from models_PointSea.mv_utils_zs import euler2mat
from einops import rearrange

def _copy_scaled_tensor(dst, src):
    """Copy/slice a pretrained tensor into a (possibly narrower) scaled tensor."""
    if dst.shape == src.shape:
        dst.copy_(src)
        return
    if dst.dim() == 4 and src.dim() == 4:
        out = min(dst.shape[0], src.shape[0])
        inp = min(dst.shape[1], src.shape[1])
        dst[:out, :inp].copy_(src[:out, :inp])
        # Extra input channels (e.g. the 4th validity/depth channel): use the
        # mean of the pretrained RGB filters as a sensible initialization.
        if dst.shape[1] > src.shape[1]:
            extra = src[:out].mean(dim=1, keepdim=True)
            dst[:out, src.shape[1]:].copy_(extra.expand(out, dst.shape[1] - src.shape[1],
                                                        dst.shape[2], dst.shape[3]))
        return
    if dst.dim() == 1 and src.dim() == 1:
        n = min(dst.numel(), src.numel())
        dst[:n].copy_(src[:n])
        return
    if dst.numel() == src.numel():
        dst.copy_(src.reshape_as(dst))

def _load_scaled_resnet(scaled, base):
    """Load ImageNet ResNet18 weights into the width-scaled network.

    The scaled net has fewer channels than the original (e.g. 16/32/64/128 vs
    64/128/256/512).  We copy the leading channels of every conv/BN tensor; the
    first conv also gets a 4th input channel initialized from the RGB mean.
    """
    base_sd = base.state_dict()
    for key, dst in scaled.state_dict().items():
        if key.startswith('head.'):
            continue
        src = base_sd.get(key)
        if src is None:
            continue
        with torch.no_grad():
            _copy_scaled_tensor(dst, src)
    # The new 1x1 head has no counterpart in the classification network.
    nn.init.kaiming_normal_(scaled.head.weight, mode='fan_in', nonlinearity='relu')
    if scaled.head.bias is not None:
        nn.init.zeros_(scaled.head.bias)
