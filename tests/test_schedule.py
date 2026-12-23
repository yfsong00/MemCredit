import unittest
from functools import partial

import torch

from memsearcher.late_decay import lr_factor


class ScheduleTests(unittest.TestCase):
    def test_equal_sample_budgets(self):
        for step in range(332):
            self.assertEqual(lr_factor(step, 220, 331, .4), lr_factor(2 * step, 440, 662, .4))

    def test_lr_after_updates(self):
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-6)
        schedule = partial(lr_factor, start=2, total=4, floor=.4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
        for expected in (1., 1., .7, .4, .4):
            opt.step()
            scheduler.step()
            self.assertAlmostEqual(scheduler.get_last_lr()[0] / 1e-6, expected)

    def test_invalid_schedule(self):
        for start, floor in [(None, .4), (50, .4), (25, None), (25, -.2)]:
            with self.assertRaises(ValueError):
                lr_factor(0, start, 50, floor)
