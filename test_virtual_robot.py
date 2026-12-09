import unittest
from virtual_robot import Pose


class PoseTests(unittest.TestCase):
    def test_boundary_and_rest(self):
        p=Pose()
        for _ in range(10):
            p.advance('A')
        self.assertEqual((p.x,p.y),(5,0))
        self.assertTrue(p.blocked)
        p.advance('rest')
        self.assertEqual((p.x,p.y),(5,0))
        self.assertFalse(p.blocked)

    def test_invalid_action(self):
        with self.assertRaises(ValueError):
            Pose().advance('motor')
