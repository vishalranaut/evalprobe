import unittest

from evalprobe.stats import paired_bootstrap_ci


class BootstrapTests(unittest.TestCase):
    def test_invalid_parameters_cannot_produce_an_interval(self):
        for options in ({"alpha": 0}, {"alpha": 1}, {"alpha": -0.1}, {"n_resamples": 0}):
            with self.assertRaises(ValueError):
                paired_bootstrap_ci([0], [1], **options)
        result = paired_bootstrap_ci([0], [1], n_resamples=1)
        self.assertEqual((result.ci_low, result.ci_high), (1, 1))

