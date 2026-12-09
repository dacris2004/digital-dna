import unittest
from digital_dna import Agent, DNA
from autonomous_preference import policy, unique_top, trial, experiment


class AutonomousPreferenceTests(unittest.TestCase):
    def test_initial_uniform(self):
        self.assertEqual(policy(Agent(DNA())), [.25]*4)

    def test_policy_bounds(self):
        a = Agent(DNA())
        for _ in range(100):
            a.observe(2, 1)
        p = policy(a)
        self.assertAlmostEqual(sum(p), 1.)
        self.assertTrue(all(x >= a.dna.exploration/4 for x in p))
        self.assertEqual(unique_top(p), 2)

    def test_control_has_no_preference(self):
        r = trial(42, 0, 'control', 'biased', 240)
        self.assertIsNone(r['top'])
        self.assertEqual(r['peak_probability'], .25)
        self.assertFalse(r['stable'])

    def test_forced_balanced(self):
        self.assertEqual(trial(42, 0, 'forced', 'uniform', 240)['visits'], [60]*4)

    def test_reproducibility(self):
        self.assertEqual(experiment([42], 4, 24), experiment([42], 4, 24))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            experiment([42], 3, 24)
        with self.assertRaises(ValueError):
            trial(42, 0, 'autonomous', 'uniform', 7)


if __name__ == '__main__':
    unittest.main()
