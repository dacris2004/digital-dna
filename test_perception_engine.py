import struct
import tempfile
import unittest
import wave
from pathlib import Path

from perception_engine import Visual, Audio, visual_features, audio_features, stimulus, perceive


class PerceptionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.image = Path(self.tmp.name)/'test.pgm'
        self.wav = Path(self.tmp.name)/'test.wav'

    def write_audio(self,samples,channels=1):
        with wave.open(str(self.wav),'wb') as f:
            f.setnchannels(channels)
            f.setsampwidth(2)
            f.setframerate(8000)
            f.writeframes(struct.pack('<'+'h'*len(samples),*samples))

    def test_visual(self):
        self.image.write_bytes(b'P2\n# test\n2 2\n255\n0 255 0 255\n')
        self.assertEqual(visual_features(self.image),Visual(.5,.5))

    def test_audio(self):
        self.write_audio([16384,-16384,16384,-16384])
        self.assertEqual(audio_features(self.wav),Audio(.5,1.))

    def test_fusion(self):
        self.image.write_bytes(b'P2 1 1 255 255')
        self.write_audio([0,0,0])
        self.assertEqual(perceive(self.image,self.wav)['stimulus'],'C')

    def test_bins(self):
        for i in range(4):
            self.assertEqual(stimulus(Visual(float(i//2),0.),Audio(float(i%2),0.)),'ABCD'[i])

    def test_invalid_visual(self):
        for data in (b'P5 1 1 255 0',b'P2 2 2 255 0',b'P2 1 1 255 256'):
            self.image.write_bytes(data)
            with self.assertRaises(ValueError):
                visual_features(self.image)

    def test_invalid_audio(self):
        self.write_audio([0,0,0,0],channels=2)
        with self.assertRaises(ValueError):
            audio_features(self.wav)

    def test_invalid_features(self):
        with self.assertRaises(ValueError):
            stimulus(Visual(float('nan'),0.),Audio(0.,0.))
