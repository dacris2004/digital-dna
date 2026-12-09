import unittest
from digital_dna import DNA, Agent, run, FixedDraw

class TestAgent(unittest.TestCase):
    def test_equal_initial(self):
        a=Agent(DNA()); self.assertAlmostEqual(a.probability(0,1,0,'full',1),.5)
    def test_budget(self):
        a=Agent(DNA()); a.energy=.5
        self.assertEqual(a.choose_and_pay(0,1,.6,'full',FixedDraw(0)),1)
        self.assertEqual(a.energy,.5)
    def test_payment(self):
        a=Agent(DNA()); self.assertEqual(a.choose_and_pay(0,1,.4,'full',FixedDraw(0)),0)
        self.assertAlmostEqual(a.energy,.6)
    def test_learning(self):
        a=Agent(DNA()); a.observe(0,1)
        self.assertGreater(a.q[0],a.q[1]); self.assertGreater(a.bond[0],a.bond[1])
    def test_ablation(self):
        a=Agent(DNA(attachment_gain=0)); a.observe(0,1)
        self.assertEqual(a.probability(0,1,.3,'full',1),a.probability(0,1,.3,'without_attachment',1))
    def test_reproducibility(self):
        args=(DNA(),[42],4,24,24)
        self.assertEqual(run(*args),run(*args))
    def test_no_feedback(self):
        a=Agent(DNA()); a.observe(0,1); q=a.q.copy(); bond=a.bond.copy()
        a.choose_and_pay(0,1,.1,'full',FixedDraw(0)); self.assertEqual(q,a.q); self.assertEqual(bond,a.bond)

if __name__=='__main__': unittest.main()
