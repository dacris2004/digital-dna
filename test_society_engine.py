import unittest

from society_engine import Peer, Society, simulate


class SocietyTests(unittest.TestCase):
    def test_reproducibility(self):
        self.assertEqual(simulate(8,500,42),simulate(8,500,42))

    def test_mutual_gate(self):
        a,b = Peer('a',1.),Peer('b',0.)
        s = Society([a,b],42)
        for _ in range(50):
            self.assertFalse(s.tick()['mutual'])
        self.assertEqual(a.attachment.bonds,{})
        self.assertEqual(b.attachment.bonds,{})

    def test_energy_and_bilateral_memory(self):
        a,b = Peer('a',1.),Peer('b',1.)
        s = Society([a,b],42)
        for _ in range(100):
            event = s.tick()
            self.assertNotEqual(event['a'],event['b'])
            self.assertTrue(0 <= a.energy <= 1 and 0 <= b.energy <= 1)
        self.assertGreater(a.attachment.bonds['b'].encounters,0)
        self.assertEqual(a.attachment.bonds['b'].encounters,b.attachment.bonds['a'].encounters)

    def test_duplicate_ids(self):
        with self.assertRaises(ValueError):
            Society([Peer('a',.5),Peer('a',.6)],42)

    def test_valid_summary(self):
        result = simulate(8,500,42)
        self.assertTrue(0 < result['mutual_interactions'] <= 500)
        self.assertEqual(len(result['peers']),8)
