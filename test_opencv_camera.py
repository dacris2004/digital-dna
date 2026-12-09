import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2=None

from opencv_camera import extract,object_boxes


@unittest.skipIf(cv2 is None,'OpenCV optional dependency')
class OpenCVTests(unittest.TestCase):
    def test_features(self):
        black=np.zeros((48,64,3),dtype=np.uint8)
        f,prev=extract(black)
        self.assertEqual(f['brightness'],0.)
        white=np.full_like(black,255)
        f,_=extract(white,prev)
        self.assertAlmostEqual(f['motion'],1.,places=5)
        self.assertAlmostEqual(f['brightness'],1.,places=5)
        self.assertAlmostEqual(f['edges'],0.,places=5)

    def test_detection_contract(self):
        class FakeNet:
            def setInput(self,blob):
                self.shape=blob.shape
            def forward(self):
                return np.array([[[[0,15,.9,.1,.2,.6,.8],[0,9,.2,0,0,.4,.4]]]],dtype=np.float32)
        result=object_boxes(FakeNet(),np.zeros((100,100,3),dtype=np.uint8))
        self.assertEqual(len(result),1)
        self.assertEqual(result[0][0],'person')

    def test_invalid_frame(self):
        with self.assertRaises(ValueError):
            extract(None)
