import math
import unittest

import torch

from Missingness_Aware import MissingnessAwareInformation


class TestMissingnessAwareInformation(unittest.TestCase):
    def setUp(self):
        self.module = MissingnessAwareInformation(eps=1e-8)

    def test_pyomnits_shapes_and_values(self):
        x_mark = torch.tensor([[[0.0], [0.2], [0.5], [0.9], [0.0]]])
        x_mask = torch.tensor(
            [[
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 0.0],
            ]]
        )

        result = self.module(x_mark, x_mask)

        self.assertEqual(result["trajectory"].shape, (1, 5, 2, 2))
        self.assertEqual(result["flat_trajectory"].shape, (1, 5, 4))
        self.assertTrue(torch.equal(
            result["valid_time_mask"],
            torch.tensor([[True, True, True, True, False]]),
        ))

        # One gap per channel means zero IQR, so the median-gap fallback is
        # 0.5 for channel 0 and 0.7 for channel 1.
        torch.testing.assert_close(
            result["gap_width"],
            torch.tensor([[0.5, 0.7]]),
        )
        self.assertTrue(result["used_fallback"].all())

        torch.testing.assert_close(
            result["time_gap"][0, :4, 0],
            torch.tensor([0.0, 0.2, 0.0, 0.4]),
        )
        self.assertEqual(result["confidence"][0, 0, 1].item(), 0.0)
        self.assertAlmostEqual(
            result["confidence"][0, 2, 1].item(),
            math.exp(-0.3 / 0.7),
            places=5,
        )
        self.assertTrue((result["trajectory"][:, -1] == 0).all())

    def test_fixed_per_channel_width(self):
        self.module.set_gap_width(torch.tensor([0.25, 0.5]))
        batch = {
            "x_mark": torch.tensor([[[0.0], [0.25], [0.5]]]),
            "x_mask": torch.tensor(
                [[[1.0, 1.0], [0.0, 0.0], [0.0, 1.0]]]
            ),
        }
        valid = torch.ones(1, 3, dtype=torch.bool)

        result = self.module.from_batch(batch, valid_time_mask=valid)

        torch.testing.assert_close(
            result["gap_width"],
            torch.tensor([[0.25, 0.5]]),
        )
        self.assertAlmostEqual(
            result["confidence"][0, 1, 0].item(),
            math.exp(-1.0),
            places=5,
        )

    def test_unsorted_valid_timestamps_are_rejected(self):
        x_mark = torch.tensor([[[0.0], [0.5], [0.2]]])
        x_mask = torch.ones(1, 3, 1)

        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            self.module(x_mark, x_mask)


if __name__ == "__main__":
    unittest.main()
