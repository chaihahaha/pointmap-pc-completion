"""Hybrid pointmap architecture: FPN + geometry channels + gated conv +
dense point-to-image cross-attention + auxiliary pointmap reconstruction.

It keeps the same SDG/SDG_l point decoders as PointSea and the same 5.05M
small backbone as the fair baseline; the added modules make it a different
method, so report its parameter count and compare under the same protocol.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from pointnet2_ops.pointnet2_utils import gather_operation as gather_points
from torchvision.models import resnet18, ResNet18_Weights

from models_PointSea.model_utils import *  # noqa: F401,F403
from models_PointSea.HybridDepsSmall import FeatureExtractor, SDG, SDG_l, local_encoder
from models_PointSea.HybridDepsCommon import _load_scaled_resnet


class _BasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, dilation,
                               dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, dilation,
                               dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class MaskedGatedConv(nn.Module):
    """Parameter-light gated convolution with an occupancy mask.

    Depthwise-separable 3x3 conv + pointwise conv (instead of two full 3x3
    convs), so the hybrid stays close to the 5.05M baseline.
    """

    def __init__(self, channels):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels)
        self.pw = nn.Conv2d(channels, channels, 1)
        self.gate_dw = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels)
        self.gate_pw = nn.Conv2d(channels, channels, 1)

    def forward(self, x, mask):
        xm = x * mask
        y = self.pw(self.dw(xm))
        g = torch.sigmoid(self.gate_pw(self.gate_dw(xm)))
        return x + y * g


class _ScaledFPNResNet(nn.Module):
    def __init__(self, planes, dilation=2, output_stride=16, head_channels=128):
        super().__init__()
        # stem /4, layer1 /4, layer2 /8, layer3 /16, layer4 /32 by default
        self.conv1 = nn.Conv2d(7, planes[0], 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(planes[0])
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.inplanes = planes[0]
        self.layer1 = self._make_layer(planes[0], 2, stride=1, dilation=1)
        self.layer2 = self._make_layer(planes[1], 2, stride=2, dilation=dilation)
        s3 = 2 if output_stride >= 16 else 1
        s4 = 2 if output_stride >= 32 else 1
        self.layer3 = self._make_layer(planes[2], 2, stride=s3, dilation=dilation)
        self.layer4 = self._make_layer(planes[3], 2, stride=s4, dilation=dilation)

        self.lat2 = nn.Conv2d(planes[1], head_channels, 1)
        self.lat3 = nn.Conv2d(planes[2], head_channels, 1)
        self.lat4 = nn.Conv2d(planes[3], head_channels, 1)
        self.smooth_dw = nn.Conv2d(head_channels, head_channels, 3, 1, 1, groups=head_channels)
        self.smooth_pw = nn.Conv2d(head_channels, head_channels, 1)
        self.bn_smooth = nn.BatchNorm2d(head_channels)
        self.gated = MaskedGatedConv(head_channels)
        # Present for _load_scaled_resnet (it initializes a head); also used as
        # a final 1x1 projection of the fused FPN feature.
        self.head = nn.Conv2d(head_channels, head_channels, 1)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.track_running_stats = False
                m.eval()

    def _make_layer(self, planes, blocks, stride=1, dilation=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes))
        layers = [_BasicBlock(self.inplanes, planes, stride, downsample, dilation=dilation)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(_BasicBlock(self.inplanes, planes, dilation=dilation))
        return nn.Sequential(*layers)

    def forward(self, x, occ_mask):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        p4 = self.lat4(f4)
        p3 = self.lat3(f3) + F.interpolate(p4, size=f3.shape[-2:], mode='bilinear', align_corners=False)
        p2 = self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode='bilinear', align_corners=False)
        # final fused map at the p3/p4 resolution (14x14 for stride 16)
        p2s = F.interpolate(p2, size=p3.shape[-2:], mode='bilinear', align_corners=False)
        out = self.relu(self.bn_smooth(self.smooth_pw(self.smooth_dw(p3 + p2s))))
        out = self.gated(out, occ_mask)
        out = self.head(out)
        return out


class FPNEncoder(nn.Module):
    def __init__(self, output_stride=16, dilation=2, pretrained=True):
        super().__init__()
        planes = [max(int(round(p * 0.25)), 8) for p in [64, 128, 256, 512]]
        base = None
        if pretrained:
            try:
                base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            except Exception as exc:
                print(f'[warning] cannot load pretrained ResNet18 ({exc}); training from scratch')
        self.net = _ScaledFPNResNet(planes, dilation=dilation, output_stride=output_stride)
        if base is not None:
            _load_scaled_resnet(self.net, base)

    def forward(self, x, occ_mask):
        return self.net(x, occ_mask)


def _sincos_2d(h, w, d, device, dtype):
    """Simple 2D sinusoidal position encoding [1, h*w, d]."""
    ys = torch.arange(h, device=device, dtype=dtype)
    xs = torch.arange(w, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    pos = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)  # N,2
    half = d // 2
    div = torch.exp(torch.arange(0, half, device=device, dtype=dtype) *
                    (-math.log(10000.0) / max(1, half)))
    ang = pos[:, :, None] * div[None, None, :]  # N,2,half
    enc = torch.cat([torch.sin(ang[:, 0]), torch.cos(ang[:, 0]),
                     torch.sin(ang[:, 1]), torch.cos(ang[:, 1])], dim=1)
    if enc.size(1) < d:
        enc = F.pad(enc, (0, d - enc.size(1)))
    return enc[:, :d].unsqueeze(0)


class PointImageFusion(nn.Module):
    """Per-point queries over 3-view image tokens (local dense fusion)."""

    def __init__(self, in_dim=832, d_model=64, nhead=4, num_views=3, img_dim=128):
        super().__init__()
        self.d_model = d_model
        self.num_views = num_views
        self.qproj = nn.Conv1d(in_dim, d_model, 1)
        self.kproj = nn.Conv1d(img_dim, d_model, 1)
        self.coord_mlp = MLP_CONV(3, [64, d_model])
        self.view_emb = nn.Parameter(torch.randn(num_views, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True, dropout=0.0)
        self.out_proj = nn.Conv1d(d_model, in_dim, 1)
        # bottleneck gate instead of a full 2*832 -> 832 conv (which alone was 1.34M)
        self.gate = nn.Sequential(
            nn.Conv1d(in_dim * 2, 16, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, in_dim, 1),
        )

    def forward(self, local_feat, local_coords, img_tokens, occ_tokens):
        # local_feat [B,C,N], local_coords [B,3,N], img_tokens [B*3,C,L],
        # occ_tokens [B*3,1,L] or [B*3,L]
        b, c, n = local_feat.shape
        c_img, l = img_tokens.shape[1], img_tokens.shape[-1]
        h = w = int(round(math.sqrt(l)))
        q = self.qproj(local_feat).transpose(1, 2) + self.coord_mlp(local_coords).transpose(1, 2)
        img_tokens = self.kproj(img_tokens)  # B*3, d_model, L
        kv = img_tokens.view(b, self.num_views, self.d_model, l).permute(0, 1, 3, 2)  # B,V,L,C
        pos = _sincos_2d(h, w, self.d_model, img_tokens.device, img_tokens.dtype)
        kv = kv + self.view_emb[None, :, None, :] + pos[:, None, :, :]
        kv = kv.reshape(b, self.num_views * l, self.d_model)
        occ = occ_tokens.view(b, self.num_views, l) > 0.5
        key_padding = ~occ.reshape(b, self.num_views * l)
        # never mask an entire query row
        all_masked = key_padding.all(dim=1)
        if all_masked.any():
            key_padding[all_masked] = False
        attn_out = self.attn(q, kv, kv, key_padding_mask=key_padding, need_weights=False)[0]
        delta = self.out_proj(attn_out.transpose(1, 2))  # B,C,N
        gate = torch.sigmoid(self.gate(torch.cat([local_feat, delta], dim=1)))
        return local_feat + gate * delta


class HybridSVFNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fp = 64
        self.fv = 128
        self.channel = 16
        self.point_feature_extractor = FeatureExtractor(out_dim=self.fp)
        self.view_distance = cfg.NETWORK.view_distance
        self.relu = nn.GELU()
        self.sa = self_attention(self.channel * 8, self.channel * 8, dropout=0.0)
        self.viewattn1 = self_attention(self.fv + self.fp, self.fv)
        self.viewattn2 = self_attention(self.fv + self.fp, self.fp)
        self.conv_out = nn.Conv1d(64, 3, kernel_size=1)
        self.conv_out1 = nn.Conv1d(self.fg_dim() + self.channel * 4, 64, kernel_size=1)
        self.ps = nn.ConvTranspose1d(self.fg_dim(), self.channel, 128, bias=True)
        self.ps_refuse = nn.Conv1d(self.fg_dim() + self.channel, self.channel * 8, kernel_size=1)
        self.output_stride = cfg.NETWORK.get('OUTPUT_STRIDE', 16)
        self.img_feature_extractor = FPNEncoder(
            output_stride=self.output_stride,
            dilation=cfg.NETWORK.get('DILATION', 2),
            pretrained=cfg.NETWORK.get('PRETRAINED_IMAGE_ENCODER', True))
        self.aux_head = nn.Conv2d(self.fv, 4, 1)
        self.posmlp = MLP_CONV(3, [64, self.fp])
        self.aux_loss = torch.tensor(0.0)

    def fg_dim(self):
        return self.fp + self.fp

    @staticmethod
    def augment_depth(depth):
        """Input 4ch (x,y,z,mask) -> 7ch (+ surface normals) and occupancy."""
        xyz = depth[:, :3]
        mask = depth[:, 3:4]
        occ = ((xyz.abs().sum(1, keepdim=True) > 1e-6) | (mask > 0.5)).float()
        z = xyz[:, 2:3]
        zx = F.pad(z, (1, 1, 0, 0), mode='replicate')
        zy = F.pad(z, (0, 0, 1, 1), mode='replicate')
        dzdx = (zx[:, :, :, 2:] - zx[:, :, :, :-2]) * 0.5
        dzdy = (zy[:, :, 2:, :] - zy[:, :, :-2, :]) * 0.5
        normal = torch.cat([-dzdx, -dzdy, torch.ones_like(z)], dim=1)
        normal = F.normalize(normal, dim=1) * occ
        return torch.cat([depth, normal], dim=1), occ

    def forward(self, points, depth):
        batch_size, _, N = points.size()
        depth_aug, occ = self.augment_depth(depth)
        size = max(1, 224 // self.output_stride)
        occ_small = F.adaptive_max_pool2d(occ, (size, size))
        fpn = self.img_feature_extractor(depth_aug, occ_small)  # [B*v,128,h,w]
        # self-supervised auxiliary reconstruction of the input pointmap
        target = F.adaptive_avg_pool2d(depth, fpn.shape[-2:])
        aux_logits = self.aux_head(fpn)
        self.aux_loss = (F.mse_loss(aux_logits[:, :3], target[:, :3]) +
                         F.binary_cross_entropy_with_logits(aux_logits[:, 3:4], target[:, 3:4]))
        f_v_tokens = fpn.flatten(2)  # [B*v,128,L]
        occ_tokens = F.adaptive_max_pool2d(occ, fpn.shape[-2:]).flatten(2)  # [B*v,1,L]
        f_v = f_v_tokens
        f_p = self.point_feature_extractor(points)

        view_point = torch.tensor([0, 0, -self.view_distance, -self.view_distance, 0, 0, 0, self.view_distance, 0],
                                  dtype=torch.float32).view(-1, 3, 3).permute(0, 2, 1).repeat(batch_size, 1, 1).to(depth.device)
        view_feature_1 = self.posmlp(view_point)

        f_v_ = self.viewattn1(torch.cat([f_v, f_p.repeat(3, 1, f_v.size(2))], 1))
        f_v_ = rearrange(f_v_, '(b v) c n -> b c v n', b=batch_size)
        f_v_ = torch.max(f_v_, dim=3)[0]
        f_v_ = self.viewattn2(torch.cat([f_v_, f_p.repeat(1, 1, f_v_.size(2))], dim=1), view_feature_1.permute(2, 0, 1))
        f_v_ = F.adaptive_max_pool1d(f_v_, 1)
        f_g = torch.cat([f_p, f_v_], 1)

        x = self.relu(self.ps(f_g))
        x = self.relu(self.ps_refuse(torch.cat([x, f_g.repeat(1, 1, x.size(2))], 1)))
        x2_d = (self.sa(x)).reshape(batch_size, self.channel * 4, N // 8)
        coarse = self.conv_out(self.relu(self.conv_out1(torch.cat([x2_d, f_g.repeat(1, 1, x2_d.size(2))], 1))))
        return f_g, coarse, f_v_tokens, occ_tokens


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.encoder = HybridSVFNet(cfg)
        self.localencoder = local_encoder(cfg)
        self.fusion = PointImageFusion(in_dim=832, d_model=64, nhead=4)
        self.merge_points = cfg.NETWORK.merge_points
        fg_dim = self.encoder.fg_dim()
        self.refine1 = SDG(fg_dim=fg_dim, ratio=cfg.NETWORK.step1, channel=32, hidden_dim=96)
        self.refine2 = SDG_l(fg_dim=fg_dim, ratio=cfg.NETWORK.step2, channel=32, hidden_dim=64)
        self.aux_loss = torch.tensor(0.0)

    def forward(self, partial, depth):
        partial = partial.transpose(1, 2).contiguous()
        feat_g, coarse, img_tokens, occ_tokens = self.encoder(partial, depth)
        local_feat, idx = self.localencoder(partial, return_idx=True)
        local_coords = torch.gather(partial, 2, idx.long().unsqueeze(1).expand(-1, 3, -1))
        local_feat = self.fusion(local_feat, local_coords, img_tokens, occ_tokens)
        coarse_merge = torch.cat([partial, coarse], dim=2)
        coarse_merge = gather_points(coarse_merge, furthest_point_sample(coarse_merge.transpose(1, 2).contiguous(), self.merge_points))
        fine1, F_L_1 = self.refine1(local_feat, coarse_merge, feat_g, partial)
        fine2 = self.refine2(local_feat, fine1, feat_g, partial, F_L_1)
        self.aux_loss = self.encoder.aux_loss
        return (coarse.transpose(1, 2).contiguous(),
                fine1.transpose(1, 2).contiguous(),
                fine2.transpose(1, 2).contiguous())
