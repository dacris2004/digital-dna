import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from adaptive_engine import State,tick
from camera_config import camera_index
from runtime_engine import Runtime,World
from social_perception import PresenceMemory


class PresenceTests(unittest.TestCase):
    def test_confirm_duration_and_departure(self):
        m=PresenceMemory()
        m.observe(True,0.)
        self.assertEqual(m.status(0.),'unknown')
        self.assertEqual(m.observe(True,.5),'face_detected')
        m.observe(True,1.)
        self.assertEqual(m.present_seconds,.5)
        m.observe(False,1.5)
        self.assertEqual(m.status(1.5),'face_detected')
        self.assertEqual(m.observe(False,2.),'no_face_detected')
        self.assertEqual((m.appearances,m.disappearances),(1,1))
        self.assertEqual(m.present_seconds,.5)

    def test_stale_not_departure(self):
        m=PresenceMemory()
        m.observe(True,0.)
        m.observe(True,.5)
        self.assertEqual(m.status(10.),'unknown')
        self.assertEqual(m.consume_attention(10.),0.)
        m.observe(True,10.)
        self.assertEqual(m.present_seconds,0.)
        self.assertEqual(m.disappearances,0)

    def test_stop_not_departure(self):
        m=PresenceMemory()
        m.observe(True,0.)
        m.observe(True,.5)
        m.end(1.)
        self.assertEqual(m.status(1.),'unknown')
        self.assertEqual(m.disappearances,0)

    def test_invalid_and_bounded(self):
        m=PresenceMemory()
        with self.assertRaises(ValueError):
            m.observe(1,0.)
        for i in range(100):
            m.observe(bool(i%2),i)
            m.observe(bool(i%2),i+.5)
        self.assertEqual(len(m.events),30)

    def test_attention_only_once(self):
        m=PresenceMemory()
        m.observe(True,0.)
        m.observe(True,.5)
        self.assertEqual(m.consume_attention(.5),.5)
        self.assertEqual(m.consume_attention(.5),0.)

    def test_attention_modulates_cue(self):
        a,b=State.new(42),State.new(42)
        with patch.object(a.rng,'choices',return_value=[None]) as first,patch.object(b.rng,'choices',return_value=[None]) as second:
            tick(a,stimulus='D')
            tick(b,stimulus='D',attention=.5)
        self.assertGreater(second.call_args.kwargs['weights'][3],first.call_args.kwargs['weights'][3])

    def test_runtime_resume_and_legacy(self):
        data=json.loads(World.new(42).encode())
        del data['presence']
        self.assertEqual(World.decode(json.dumps(data)).presence.samples,0)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'world.sqlite3'
            r=Runtime(p)
            with patch('runtime_engine.time.time',return_value=10.):
                r.observe_presence({'detected':True})
                r.observe_presence({'detected':True})
                r=Runtime(p)
                self.assertEqual(r.status()['presence']['samples'],2)
                r.advance()
                self.assertEqual(r.status()['events'][0]['social_attention'],.5)
                r.advance()
                self.assertEqual(r.status()['events'][0]['social_attention'],0.)
                r.observe_presence({'stop':True})
                self.assertEqual(r.status()['presence']['status'],'unknown')

    def test_camera_config(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'.env'
            p.write_text('OTHER=secret\nDIGITAL_DNA_CAMERA=1 # local\n')
            self.assertEqual(camera_index(p,{}),1)
            self.assertEqual(camera_index(p,{'DIGITAL_DNA_CAMERA':'2'}),2)
            with self.assertRaises(ValueError):
                camera_index(p,{'DIGITAL_DNA_CAMERA':'-1'})
