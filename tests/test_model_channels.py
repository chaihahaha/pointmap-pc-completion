import unittest
import torch

torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self

import scripts.cpu_pointnet2 as cpu
cpu.patch()

from config_completion3d import cfg
from models_PointSea.PointSea_small import _scaled_resnet
from models_PointSea.PointSea import ResEncoder as FullResEncoder


class TestChannelAndPretrainedInit(unittest.TestCase):
    def test_scaled_resnet_4ch_pretrained(self):
        m = _scaled_resnet(0.25, 128, in_channels=4, pretrained=True)
        self.assertEqual(tuple(m.conv1.weight.shape), (16, 4, 7, 7))
        # Extra 4th channel initialized from the mean of the RGB filters.
        self.assertTrue(torch.allclose(m.conv1.weight[:, 3],
                                       m.conv1.weight[:, :3].mean(dim=1)))
        self.assertEqual(tuple(m.head.weight.shape), (128, 128, 1, 1))

    def test_scaled_resnet_3ch(self):
        m = _scaled_resnet(0.25, 128, in_channels=3, pretrained=True)
        self.assertEqual(tuple(m.conv1.weight.shape), (16, 3, 7, 7))

    def test_full_resnet_3_4ch(self):
        m3 = FullResEncoder(in_channels=3, pretrained=True)
        self.assertEqual(tuple(m3.conv1.weight.shape), (64, 3, 7, 7))
        m4 = FullResEncoder(in_channels=4, pretrained=True)
        self.assertEqual(tuple(m4.conv1.weight.shape), (64, 4, 7, 7))
        self.assertTrue(torch.allclose(m4.conv1.weight[:, 3],
                                       m4.conv1.weight[:, :3].mean(dim=1)))

    def test_small_model_forward_cpu(self):
        cfg.NETWORK.VIEW_CHANNELS = 4
        cfg.NETWORK.PRETRAINED_IMAGE_ENCODER = False
        from models_PointSea.PointSea_small import Model
        model = Model(cfg).eval()
        partial = torch.randn(1, 2048, 3)
        view = torch.randn(3, 4, 224, 224)
        with torch.no_grad():
            out = model(partial, view)
        self.assertEqual([tuple(o.shape) for o in out],
                         [(1, 256, 3), (1, 1024, 3), (1, 8192, 3)])


if __name__ == '__main__':
    unittest.main()
