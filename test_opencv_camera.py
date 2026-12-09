import unittest
from unittest.mock import Mock, patch

try:
    import cv2
    import numpy as np
except ImportError:
    cv2=None

from opencv_camera import extract,object_boxes,read_frame,load_face_detector,face_boxes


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

    def test_bundled_face_cascade(self):
        cascade=load_face_detector()
        self.assertEqual(face_boxes(cascade,np.zeros((100,100,3),dtype=np.uint8)),[])

    def test_face_coordinates(self):
        cascade=Mock()
        cascade.detectMultiScale.return_value=[(50,60,100,120)]
        boxes=face_boxes(cascade,np.zeros((960,1280,3),dtype=np.uint8))
        self.assertEqual(boxes,[('face',None,(100,120,300,360))])
        gray=cascade.detectMultiScale.call_args.args[0]
        self.assertEqual(gray.shape,(480,640))

    def test_invalid_frame(self):
        with self.assertRaises(ValueError):
            extract(None)


class FrameRetryTests(unittest.TestCase):
    def test_transient_empty_frames(self):
        capture=Mock()
        frame=Mock(size=100)
        capture.read.side_effect=[(False,None),(True,None),(True,Mock(size=0)),(True,frame)]
        with patch('opencv_camera.time.sleep'):
            self.assertIs(read_frame(capture),frame)
        self.assertEqual(capture.read.call_count,4)

    def test_timeout(self):
        capture=Mock()
        capture.read.return_value=(False,None)
        with patch('opencv_camera.time.monotonic',side_effect=[0,0.2,1.1]), patch('opencv_camera.time.sleep'):
            with self.assertRaisesRegex(ValueError,'no valid frames'):
                read_frame(capture,1)

    def test_cancel_during_retry(self):
        capture=Mock()
        capture.read.return_value=(False,None)
        with self.assertRaises(KeyboardInterrupt):
            read_frame(capture,pump=lambda:ord('q'))
