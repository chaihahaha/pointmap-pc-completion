"""Full-size (~64M) hybrid pointmap model.

Base widths follow the original 64M PointSea (ResNet18 / 512 image channels,
FeatureExtractor 256, channel 64, SDG 128/768, SDG_l 128/512), plus the hybrid
FPN/high-resolution pointmap encoder, normals, mask-gated conv, dense
point-to-image cross-attention, and auxiliary pointmap reconstruction.
The decoder hidden sizes can be reduced via `hybrid_hidden1/2` to keep the total
parameter count matched to the original 64M PointSea.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torchvision.models import resnet18, ResNet18_Weights

from models_PointSea.model_utils import *  # noqa: F401,F403
from pointnet2_ops.pointnet2_utils import gather_operation as gather_points
from models_PointSea.HybridDepsFull import FeatureExtractor, SDG, SDG_l, local_encoder
from models_PointSea.PointSea_hybrid import (
    MaskedGatedConv, PointImageFusion, _BasicBlock,
)
from models_PointSea.HybridDepsCommon import _load_scaled_resnet


class _ScaledFPNResNetFull(nn.Module):
    def __init__(self, planes, dilation=2, output_stride=16,
                 head_channels=128, out_channels=512):
        super().__init__()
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
        self.head = nn.Conv2d(head_channels, out_channels, 1)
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
        p2s = F.interpolate(p2, size=p3.shape[-2:], mode='bilinear', align_corners=False)
        out = self.relu(self.bn_smooth(self.smooth_pw(self.smooth_dw(p3 + p2s))))
        out = self.gated(out, occ_mask)
        return self.head(out)


class FPNEncoderFull(nn.Module):
    def __init__(self, output_stride=16, dilation=2, pretrained=True,
                 head_channels=128, out_channels=512):
        super().__init__()
        base = None
        if pretrained:
            try:
                base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            except Exception as exc:
                print(f'[warning] cannot load pretrained ResNet18 ({exc}); training from scratch')
        self.net = _ScaledFPNResNetFull([64, 128, 256, 512], dilation=dilation,
                                        output_stride=output_stride,
                                        head_channels=head_channels,
                                        out_channels=out_channels)
        if base is not None:
            _load_scaled_resnet(self.net, base)

    def forward(self, x, occ_mask):
        return self.net(x, occ_mask)


class HybridSVFNetFull(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fp = 256
        self.fv = 512
        self.channel = 64
        self.point_feature_extractor = FeatureExtractor()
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
        self.img_feature_extractor = FPNEncoderFull(
            output_stride=self.output_stride,
            dilation=cfg.NETWORK.get('DILATION', 2),
            pretrained=cfg.NETWORK.get('PRETRAINED_IMAGE_ENCODER', True),
            head_channels=cfg.NETWORK.get('HYBRID_FPN_CHANNELS', 128),
            out_channels=self.fv)
        self.aux_head = nn.Conv2d(self.fv, 4, 1)
        self.posmlp = MLP_CONV(3, [64, self.fp])
        self.aux_loss = torch.tensor(0.0)

    def fg_dim(self):
        return 512

    @staticmethod
    def augment_depth(depth):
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
        fpn = self.img_feature_extractor(depth_aug, occ_small)  # [B*v,512,h,w]
        target = F.adaptive_avg_pool2d(depth, fpn.shape[-2:])
        aux_logits = self.aux_head(fpn)
        self.aux_loss = (F.mse_loss(aux_logits[:, :3], target[:, :3]) +
                         F.binary_cross_entropy_with_logits(aux_logits[:, 3:4], target[:, 3:4]))
        f_v = fpn.flatten(2)
        occ_tokens = F.adaptive_max_pool2d(occ, fpn.shape[-2:]).flatten(2)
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
        return f_g, coarse, f_v, occ_tokens


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.encoder = HybridSVFNetFull(cfg)
        self.localencoder = local_encoder(cfg)
        self.fusion = PointImageFusion(
            in_dim=832,
            d_model=cfg.NETWORK.get('HYBRID_FUSION_DIM', 64),
            nhead=4, img_dim=512)
        self.merge_points = cfg.NETWORK.merge_points
        hidden1 = cfg.NETWORK.get('HYBRID_HIDDEN1', 768)
        hidden2 = cfg.NETWORK.get('HYBRID_HIDDEN2', 512)
        self.refine1 = SDG(ratio=cfg.NETWORK.step1, channel=128, hidden_dim=hidden1)
        self.refine2 = SDG_l(ratio=cfg.NETWORK.step2, channel=128, hidden_dim=hidden2)
        self.aux_loss = torch.tensor(0.0)

    def forward(self, partial, depth):
        partial = partial.transpose(1, 2).contiguous()
        feat_g, coarse, img_tokens, occ_tokens = self.encoder(partial, depth)
        local_feat, idx = self.localencoder(partial, return_idx=True)
        local_coords = torch.gather(partial, 2, idx.long().unsqueeze(1).expand(-1, 3, -1))
        local_feat = self.fusion(local_feat, local_coords, img_tokens, occ_tokens)
        coarse_merge = torch.cat([partial, coarse], dim=2)
        coarse_merge = gather_points(coarse_merge, furthest_point_sample(
            coarse_merge.transpose(1, 2).contiguous(), self.merge_points))
        fine1, F_L_1 = self.refine1(local_feat, coarse_merge, feat_g, partial)
        fine2 = self.refine2(local_feat, fine1, feat_g, partial, F_L_1)
        self.aux_loss = self.encoder.aux_loss
        return (coarse.transpose(1, 2).contiguous(),
                fine1.transpose(1, 2).contiguous(),
                fine2.transpose(1, 2).contiguous())
