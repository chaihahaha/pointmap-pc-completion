import unittest
import torch

from utils.loss_utils import (
    chamfer, chamfer_sqrt, chamfer_single_side, chamfer_single_side_sqrt,
    calc_cd, calc_dcd,
)


def brute_directional(a, b):
    d = torch.cdist(a, b)  # Euclidean distances
    return d.min(dim=-1).values, d.min(dim=1).values


class TestChamferConventions(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.a = torch.randn(2, 128, 3)
        self.b = torch.randn(2, 256, 3)

    def test_euclidean_equals_bruteforce(self):
        d1, d2 = brute_directional(self.a, self.b)
        expected = d1.mean() + d2.mean()
        self.assertAlmostEqual(chamfer_sqrt(self.a, self.b).item(), expected.item(), places=5)

    def test_squared_equals_bruteforce(self):
        d1, d2 = brute_directional(self.a, self.b)
        expected = (d1 ** 2).mean() + (d2 ** 2).mean()
        self.assertAlmostEqual(chamfer(self.a, self.b).item(), expected.item(), places=5)

    def test_single_side(self):
        d1, _ = brute_directional(self.a, self.b)
        self.assertAlmostEqual(chamfer_single_side_sqrt(self.a, self.b).item(),
                               d1.mean().item(), places=5)
        self.assertAlmostEqual(chamfer_single_side(self.a, self.b).item(),
                               (d1 ** 2).mean().item(), places=5)

    def test_manhattan_is_not_used(self):
        # p1=origin, p2=(2,3,0): Euclidean=3.6056, Manhattan=5.
        a = torch.zeros(1, 1, 3)
        b = torch.tensor([[[2.0, 3.0, 0.0]]])
        self.assertAlmostEqual(chamfer_sqrt(a, b).item(), 2 * 13 ** 0.5, places=5)
        self.assertAlmostEqual(chamfer(a, b).item(), 26.0, places=5)

    def test_calc_cd_matches_definitions(self):
        cd_p, cd_t = calc_cd(self.a, self.b)
        d1, d2 = brute_directional(self.a, self.b)
        self.assertAlmostEqual(cd_p.mean().item(),
                               0.5 * (d1.mean() + d2.mean()).item(), places=5)
        self.assertAlmostEqual(cd_t.mean().item(),
                               ((d1 ** 2).mean() + (d2 ** 2).mean()).item(), places=5)
        # The lower bound used in the audit: cd_t >= 2 * cd_p^2 (per batch mean is
        # not exactly the same, but the per-sample inequality holds).
        self.assertTrue(torch.all(cd_t + 1e-8 >= 2 * cd_p ** 2))

    def test_dcd_identical_is_zero(self):
        dcd, _, _ = calc_dcd(self.a, self.a)
        self.assertLess(dcd.max().item(), 1e-6)
        _, _, f1 = calc_cd(self.a, self.a, calc_f1=True)
        self.assertTrue(torch.allclose(f1, torch.ones_like(f1)))


if __name__ == '__main__':
    unittest.main()
