import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from multimodal import AcousticMemory,FeedbackMemory,choose_goal,goal_bias,report
from runtime_engine import Runtime,World
from long_run import benchmark


class MultimodalTests(unittest.TestCase):
    def test_audio_validation_and_expiry(self):
        m=AcousticMemory()
        with self.assertRaises(ValueError):
            m.observe({'rms':.9,'peak':.1,'zero_crossings':0},0)
        m.observe({'rms':.2,'peak':.3,'zero_crossings':.1},0)
        self.assertIsNone(m.consume(4))
        m.observe({'rms':.1,'peak':.2,'zero_crossings':0},5)
        self.assertAlmostEqual(m.means['rms'],.15)
        self.assertIsNotNone(m.consume(5))
        self.assertIsNone(m.consume(5))
        m.stop()
        self.assertEqual(m.snapshot(5)['status'],'unknown')

    def test_audio_and_visual_priority(self):
        w=World.new(42)
        f={'rms':.2,'peak':.3,'zero_crossings':0}
        w.audio.observe(f,1)
        self.assertEqual(w.tick(now=1)['cue_source'],'audio')
        w.audio.observe(f,2)
        w.observe_visual(dict(brightness=.8,contrast=.2,motion=.1,red=.7,green=.6,blue=.5,edges=.1))
        e=w.tick(now=2)
        self.assertEqual(e['cue_source'],'visual')
        self.assertEqual(e['audio'],f)
        self.assertIsNone(w.tick(now=2)['audio'])

    def test_legacy_and_resume(self):
        w=World.new(42)
        data=json.loads(w.encode())
        for k in ('audio','episodes','feedback','goals_enabled','last_goal'):
            del data[k]
        other=World.decode(json.dumps(data))
        self.assertEqual(other.episodes.total,0)
        self.assertFalse(other.goals_enabled)
        w.goals_enabled=True
        for n in range(80):
            w.tick(now=n)
        self.assertEqual(len(w.episodes.records),64)
        self.assertEqual(w.episodes.total,80)
        other=World.decode(w.encode())
        self.assertEqual(w.tick(now=81),other.tick(now=81))
        self.assertEqual(w.encode(),other.encode())

    def test_feedback_and_recall(self):
        with tempfile.TemporaryDirectory() as d:
            r=Runtime(Path(d)/'world.sqlite3')
            r.advance()
            action=r.status()['events'][0]['action']
            result=r.give_feedback(1,1)
            self.assertAlmostEqual(result['scores'][action],.2)
            with self.assertRaises(ValueError):
                r.give_feedback(1,-1)
            r.advance()
            with self.assertRaises(ValueError):
                r.give_feedback(1,-1)
            r.give_feedback(2,-1)
            self.assertEqual(len(r.recall()),2)
            self.assertEqual(Runtime(r.path).status()['feedback']['total'],2)
            with self.assertRaises(ValueError):
                r.recall('invalid')

    def test_goal_selection_and_bounds(self):
        w=World.new(42)
        w.state.agent.energy=0.
        selected,_=choose_goal(w.state.agent)
        self.assertEqual(selected,'recharge')
        self.assertEqual(goal_bias(w.state.agent,selected)['rest'],.15)
        w.goals_enabled=True
        e=w.tick(now=0)
        self.assertEqual(e['goal'],'recharge')
        self.assertEqual(e['action'],'rest')
        self.assertIn('Ciclul',report(w.snapshot()))

    def test_feedback_bounds(self):
        f=FeedbackMemory()
        for i in range(1,101):
            f.apply(i,'A',1)
        self.assertLessEqual(f.bias()['A'],.1)
        self.assertEqual(len(f.recent),64)

    def test_long_run(self):
        a=benchmark([42,123],100)
        self.assertEqual(a,benchmark([42,123],100))
        self.assertTrue(all(x['checkpoint_verified'] for x in a['runs']))
        self.assertTrue(all(sum(x['actions'].values())==100 for x in a['runs']))
