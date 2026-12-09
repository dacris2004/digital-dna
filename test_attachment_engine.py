import unittest
from attachment_engine import Attachment


class AttachmentTests(unittest.TestCase):
    def test_selective_affinity(self):
        a = Attachment()
        for _ in range(100):
            a.encounter("A", .9, 1., True)
            a.encounter("B", .2, .5, True)
        self.assertEqual(a.preferred(), "A")
        self.assertGreater(a.value("A"), a.value("B"))

    def test_mutual_required(self):
        a = Attachment()
        self.assertFalse(a.encounter("A", 1., 1., False))
        self.assertEqual(a.bonds, {})

    def test_decay(self):
        a = Attachment()
        a.encounter("A", 1., 1., True)
        before = a.value("A")
        a.elapse(100)
        self.assertLess(a.value("A"), before)
        self.assertGreater(a.value("A"), 0)

    def test_invalid(self):
        a = Attachment()
        for reward in (-1, float("nan"), 2, True):
            with self.assertRaises(ValueError):
                a.encounter("A", reward, 1., True)
        self.assertEqual(a.bonds, {})

    def test_ties(self):
        a = Attachment()
        for p in ("A", "B"):
            a.encounter(p, 1., 1., True)
        self.assertIsNone(a.preferred())
