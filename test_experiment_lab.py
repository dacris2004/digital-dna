import unittest

from experiment_lab import benchmark,paired_trial,scene
from runtime_engine import World


class LabTests(unittest.TestCase):
    def test_reproducibility(self):
        self.assertEqual(benchmark([42,123],64),benchmark([42,123],64))

    def test_accounting(self):
        t=benchmark([42,123],240)['totals']
        self.assertGreater(t['probes'],0)
        self.assertGreater(t['feasible'],0)
        self.assertLessEqual(t['feasible'],t['probes'])
        self.assertEqual(t['feasible'],sum(t[k] for k in ('both','neither','attention_only','control_only')))
        self.assertEqual(t['attention_matches'],t['both']+t['attention_only'])
        self.assertEqual(t['control_matches'],t['both']+t['control_only'])

    def test_off_does_not_change_default_without_attention(self):
        a,b=World.new(42),World.new(42)
        for t in range(20):
            self.assertEqual(a.tick(now=t),b.tick(now=t,enable_attention=False))
        self.assertEqual(a.encode(),b.encode())

    def test_no_probes(self):
        r=benchmark([42],1)
        self.assertEqual(r['totals']['probes'],0)
        self.assertIsNone(r['cue_match_rates']['difference'])

    def test_validation(self):
        for seeds in ([],[42,42],[True]):
            with self.assertRaises(ValueError):
                benchmark(seeds,24)
        with self.assertRaises(ValueError):
            paired_trial(42,0)
