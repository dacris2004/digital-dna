import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from runtime_engine import Runtime, World
from visual_memory import VisualMemory


def features(brightness=.8,motion=.1):
    return dict(brightness=brightness,contrast=.2,motion=motion,red=.7,green=.6,blue=.5,edges=.1)


class VisionTests(unittest.TestCase):
    def test_bins(self):
        m=VisualMemory()
        for b in (0.,1.):
            for d in (0.,1.):
                self.assertEqual(m.observe(features(b,d)),'ABCD'[2*int(b)+int(d)])
        self.assertEqual(m.total,4)
        self.assertEqual(len(m.bins),4)

    def test_bounded_means(self):
        m=VisualMemory()
        m.observe(features(.8))
        m.observe(features(.6))
        self.assertAlmostEqual(m.bins['D']['means']['brightness'],.7)
        m.outcome('D','D',1)
        self.assertEqual(m.bins['D']['reward_sum'],1)
        self.assertEqual(m.bins['D']['matches'],1)

    def test_validation(self):
        m=VisualMemory()
        for invalid in ({},features(motion=float('nan')),features(brightness=True),{**features(),'frame':'raw'}):
            with self.assertRaises(ValueError):
                m.observe(invalid)
        self.assertEqual(m.total,0)

    def test_old_world_compatible(self):
        data=json.loads(World.new(42).encode())
        del data['vision'],data['visual_pending']
        w=World.decode(json.dumps(data))
        self.assertEqual(w.vision.total,0)
        self.assertFalse(w.visual_pending)
        self.assertEqual(w.state.step,0)

    def test_resume_and_cue_once(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'world.sqlite3'
            r=Runtime(p)
            r.observe_visual(features())
            r=Runtime(p)
            self.assertEqual(r.status()['vision']['total'],1)
            r.advance(2)
            events=r.status()['events']
            self.assertEqual(events[1]['cue_source'],'visual')
            self.assertEqual(events[1]['cue'],'D')
            self.assertIsNone(events[0]['cue'])
            self.assertEqual(r.status()['vision']['bins']['D']['consumed'],1)

    def test_latest_cue_replaces_previous(self):
        w=World.new(42)
        w.observe_visual(features())
        w.observe_visual(features(0.,0.))
        e=w.tick()
        self.assertEqual(e['cue'],'A')
        self.assertEqual(w.vision.bins['D']['consumed'],0)
        self.assertEqual(w.vision.bins['A']['consumed'],1)

    def test_synthetic_override(self):
        w=World.new(42)
        w.observe_visual(features())
        w.observe(dict(brightness=.1,contrast=0,rms=0,zero_crossings=0))
        self.assertEqual(w.tick()['cue_source'],'synthetic')
        self.assertEqual(w.vision.bins['D']['consumed'],0)
