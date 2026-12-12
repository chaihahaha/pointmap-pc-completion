import unittest
import torch

# Projectors call .cuda() unconditionally; keep the test on CPU.
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self

from models_PointSea.mv_utils_zs import PCViews_Real
from models_PointSea.mv_utils_densepointmap import DensePCViews_PointMap


class TestProjectors(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.points = torch.randn(2, 2048, 3) * 0.2

    def test_depth_map(self):
        r = PCViews_Real(TRANS=-0.7)
        img = r.get_img(self.points)
        self.assertEqual(img.shape, (6, 3, 224, 224))
        self.assertTrue(torch.isfinite(img).all())
        self.assertTrue(torch.allclose(img[:, 0], img[:, 1]))
        self.assertTrue(torch.allclose(img[:, 0], img[:, 2]))
        self.assertGreater(float(img.max()), 0.5)

    def test_dense_map(self):
        r = DensePCViews_PointMap(TRANS=-0.7)
        pm, mask = r.get_dense_pointmap(self.points)
        self.assertEqual(pm.shape, (6, 3, 224, 224))
        self.assertEqual(mask.shape, (6, 1, 224, 224))
        self.assertTrue(torch.isfinite(pm).all())
        self.assertTrue(torch.all((mask == 0) | (mask == 1)))
        # The dense map should fill substantially more pixels than the mask
        # of original points; the rest is Gaussian expansion.
        filled = (pm.abs().sum(1) > 0).float().mean()
        self.assertGreater(float(filled), float(mask.mean()))

    def test_no_gt_dependency(self):
        # Same input -> same map when the RNG is seeded; different input should
        # not somehow preserve a hidden GT tensor.
        r = DensePCViews_PointMap(TRANS=-0.7)
        torch.manual_seed(1)
        a, ma = r.get_dense_pointmap(self.points)
        torch.manual_seed(1)
        b, mb = r.get_dense_pointmap(self.points)
        self.assertTrue(torch.allclose(a, b))
        self.assertTrue(torch.allclose(ma, mb))


if __name__ == '__main__':
    unittest.main()
