import json
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from adaptive_cognition import AdaptiveCognition,EXPERTS
from adaptive_benchmark import benchmark,reversal
from runtime_engine import World,Runtime

KEY='A/quiet/none_detected'


def event(step,reward=1,action='A'):
    return {'step':step,'action':action,'reward':reward,'energy':.5,'pose':{'blocked':False}}


class AdaptiveTests(unittest.TestCase):
    def test_preupdate_learning_and_weights(self):
        a=AdaptiveCognition()
        a.observe(KEY,event(1),[.25]*4)
        self.assertAlmostEqual(a.last_prediction['experts']['q'],.25)
        self.assertAlmostEqual(a.last_prediction['estimate'],.4375)
        self.assertAlmostEqual(a.totals['ensemble'],.5625**2)
        for i in range(2,50):
            a.observe(KEY,event(i),[.8]*4)
        pred,w,p=a.forecasts(KEY,'A',.8)
        self.assertAlmostEqual(sum(w.values()),1.)
        self.assertTrue(all(0<=v<=1 for v in pred.values()))
        self.assertTrue(.8<=p<=1)

    def test_consolidation_bounded(self):
        a=AdaptiveCognition()
        for i in range(1100):
            a.observe(KEY,event(i+1,None,'rest'),[.5]*4)
        self.assertEqual(len(a.summaries),16)
        self.assertEqual(a.summaries[-1]['end'],1088)
        self.assertEqual(a.summaries[-1]['nonrest'],0)
        self.assertIsNone(a.summaries[-1]['ensemble_brier'])
        self.assertEqual(a.window['ticks'],12)

    def test_shadow_and_planning(self):
        w=World.new(42)
        w.environment.enabled=True
        a=w.adaptive
        self.assertFalse(any(a.plan(w.state.agent,w.pose,w.environment,KEY).values()))
        a.enabled=True
        w.pose.x=w.pose.y=0
        bias=a.plan(w.state.agent,w.pose,w.environment,KEY)
        self.assertEqual(bias['A'],-.25)
        self.assertEqual(bias['D'],-.25)
        target=list(a.target)
        a.plan(w.state.agent,w.pose,w.environment,KEY)
        self.assertEqual(a.target,target)
        self.assertEqual(a.target_age,2)
        w.state.agent.energy=0
        self.assertEqual(a.plan(w.state.agent,w.pose,w.environment,KEY)['rest'],.15)

    def test_legacy_and_resume(self):
        w=World.new(42)
        data=json.loads(w.encode())
        del data['adaptive']
        self.assertFalse(World.decode(json.dumps(data)).adaptive.enabled)
        w.environment.enabled=w.adaptive.enabled=True
        for i in range(130):
            w.tick(now=i)
        self.assertEqual(w.adaptive.ticks,130)
        self.assertEqual(len(w.adaptive.summaries),2)
        other=World.decode(w.encode())
        self.assertEqual(w.tick(now=130),other.tick(now=130))
        self.assertEqual(w.encode(),other.encode())

    def test_runtime_switches(self):
        with tempfile.TemporaryDirectory() as d:
            r=Runtime(Path(d)/'world.sqlite3')
            r.set_initiative(True)
            r.set_adaptive(True)
            r.advance(2)
            self.assertTrue(Runtime(r.path).status()['adaptive']['enabled'])
            self.assertTrue(r.status()['adaptive']['last_plan'])
            r.set_initiative(False)
            self.assertEqual(r.status()['adaptive']['last_plan'],{})
            with self.assertRaises(ValueError):
                r.set_adaptive(1)
            r.set_adaptive(False)
            self.assertFalse(r.status()['adaptive']['enabled'])

    def test_reversal_and_benchmark(self):
        r=reversal(42,500)
        self.assertEqual(r,reversal(42,500))
        self.assertTrue(all(0<=x<=1 for x in r['brier'].values()))
        a=benchmark([42],100)
        self.assertEqual(a,benchmark([42],100))
        self.assertEqual(a['total_ticks'],300)
        self.assertTrue(all(x['checkpoint_verified'] for x in a['runs']))
