import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from conversation_memory import ConversationMemory
from world_model import WorldModel
from runtime_engine import Runtime,World
from world_benchmark import benchmark

FEATURES=dict(brightness=.8,contrast=.2,motion=.1,red=.7,green=.6,blue=.5,edges=.1)
AUDIO=dict(rms=.2,peak=.3,zero_crossings=.1)


class WorldModelTests(unittest.TestCase):
    def test_objects_and_expiry(self):
        m=WorldModel()
        for bad in (['person'],['chair','chair'],['face'],[{}],'chair'):
            with self.assertRaises(ValueError):
                m.observe_objects(bad,0)
        m.observe_objects(['chair','bottle'],0)
        c=m.context('D','visual',AUDIO,1)
        self.assertEqual(c['objects'],['bottle','chair'])
        self.assertEqual(c['key'],'D/loud/detected')
        self.assertIsNone(m.context(None,None,None,1)['objects'])
        m.observe_objects([],2)
        self.assertEqual(m.context(None,None,None,2)['key'],'-/-/none_detected')
        m.observe_objects(['chair'],2)
        self.assertIsNone(m.context(None,None,None,6)['objects'])
        m.stop_objects()
        self.assertEqual(m.snapshot(6)['object_status'],'unknown')
        self.assertEqual(m.object_counts['chair'],2)

    def test_learning_preupdate_and_bounded(self):
        m=WorldModel()
        c={'key':'D/loud/detected'}
        e={'action':'A','reward':1,'pose':{'x':1,'y':2,'blocked':False}}
        m.learn(c,e,[.25]*4)
        self.assertEqual(m.model_error,.5)
        self.assertEqual(m.baseline_error,.75)
        self.assertAlmostEqual(m.estimate(c['key'],'A'),2/3)
        m.learn(c,e,[.5]*4)
        self.assertAlmostEqual(m.model_error,.5+1/3)
        self.assertEqual(m.cells['1,2'],2)

    def test_initiative_and_resume(self):
        w=World.new(42)
        d=json.loads(w.encode())
        del d['environment']
        self.assertFalse(World.decode(json.dumps(d)).environment.enabled)
        w.environment.enabled=True
        for i in range(120):
            w.observe_visual(FEATURES)
            w.audio.observe(AUDIO,i)
            w.environment.observe_objects(['chair'],i)
            e=w.tick(now=i)
            self.assertFalse(e['actuation'])
            self.assertTrue(0<=e['energy']<=1)
            self.assertIn('goal',e['initiative'])
        self.assertLessEqual(len(w.environment.cells),121)
        self.assertLessEqual(len(w.environment.contexts),45)
        other=World.decode(w.encode())
        self.assertEqual(w.tick(now=121),other.tick(now=121))
        self.assertEqual(w.encode(),other.encode())

    def test_scene_atomic_and_feedback_compatible(self):
        with tempfile.TemporaryDirectory() as d:
            r=Runtime(Path(d)/'world.sqlite3')
            with patch('runtime_engine.time.time',return_value=10.):
                before=r.status()
                with self.assertRaises(ValueError):
                    r.observe_scene({'features':{},'labels':['chair']})
                self.assertEqual(before,r.status())
                r.observe_scene({'features':FEATURES,'labels':['chair']})
                r.observe_audio(AUDIO)
                r.set_initiative(True)
                r.advance()
                s=r.status()
                self.assertEqual(s['environment']['last_context']['key'],'D/loud/detected')
                self.assertEqual(s['events'][0]['context']['objects'],['chair'])
                self.assertEqual(r.give_feedback(1,1)['total'],1)
                self.assertEqual(Runtime(r.path).status()['environment']['object_samples'],1)

    def test_conversation_memory(self):
        m=ConversationMemory()
        for i in range(10):
            m.append(str(i),{'text':'answer','source':'deterministic','step':i})
        self.assertEqual(len(m.history()),6)
        self.assertEqual(m.history()[0]['question'],'4')
        m.history()[0]['question']='mutated'
        self.assertEqual(m.history()[0]['question'],'4')
        m.clear()
        self.assertEqual(m.history(),[])

    def test_benchmark(self):
        a=benchmark([42,123],100)
        self.assertEqual(a,benchmark([42,123],100))
        self.assertEqual(a['total_ticks'],400)
        self.assertTrue(all(x['checkpoint_verified'] for x in a['runs']))
