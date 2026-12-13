import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import asdict
from metacognition import Metacognition,STRATEGIES
from adaptive_cognition import AdaptiveCognition
from meta_benchmark import benchmark,stress
from runtime_engine import Runtime,World

KEY='A/quiet/none_detected'


def event(i,reward=1,action='A'):
    return {'step':i,'action':action,'reward':reward,'energy':.5,'pose':{'blocked':False}}


class MetaTests(unittest.TestCase):
    def test_support_and_preupdate_calibration(self):
        a=AdaptiveCognition()
        m=Metacognition()
        before=m.assess(a,KEY,'A',.5)
        self.assertTrue(before['insufficient'])
        self.assertAlmostEqual(before['uncertainty'],.75)
        for i in range(1,81):
            e=event(i)
            m.observe(KEY,e,[.5]*4,a,False)
            a.observe(KEY,e,[.5]*4)
        after=m.assess(a,KEY,'A',.5)
        self.assertFalse(after['insufficient'])
        self.assertLess(after['uncertainty'],before['uncertainty'])
        self.assertAlmostEqual(m.snapshot()['brier'],a.snapshot()['brier']['ensemble'])
        self.assertEqual(sum(b['n'] for b in m.bins),80)
        self.assertTrue(0<=m.snapshot()['ece']<=1)

    def test_shadow_policy_unchanged(self):
        w=World.new(42)
        w.environment.enabled=w.adaptive.enabled=True
        base=w.adaptive.plan(w.state.agent,w.pose,w.environment,KEY)
        out=w.meta.choose(w.state.agent,w.pose,w.environment,w.adaptive,KEY,base)
        self.assertEqual(base,out)
        self.assertFalse(w.meta.last_assessment['active'])
        w.meta.enabled=True
        w.adaptive.enabled=False
        self.assertEqual(w.meta.choose(w.state.agent,w.pose,w.environment,w.adaptive,KEY,base),base)

    def test_strategy_bounds_and_energy(self):
        w=World.new(42)
        w.environment.enabled=w.adaptive.enabled=w.meta.enabled=True
        w.state.agent.energy=0.
        base=w.adaptive.plan(w.state.agent,w.pose,w.environment,KEY)
        out=w.meta.choose(w.state.agent,w.pose,w.environment,w.adaptive,KEY,base)
        self.assertEqual(w.meta.last_assessment['strategy'],'recharge')
        self.assertEqual(w.meta.last_assessment['suggested'],'rest')
        self.assertTrue(all(-.25<=v<=.25 for v in out.values()))
        w.state.agent.energy=1.
        w.pose.x=w.pose.y=0
        base=w.adaptive.plan(w.state.agent,w.pose,w.environment,KEY)
        out=w.meta.choose(w.state.agent,w.pose,w.environment,w.adaptive,KEY,base)
        self.assertNotIn(w.meta.last_assessment['suggested'],('A','D'))
        self.assertEqual(out['A'],-.25)
        self.assertEqual(out['D'],-.25)

    def test_drift_alert_and_bounded_windows(self):
        m=Metacognition()
        a=AdaptiveCognition()
        for i in range(1,100):
            m.observe(KEY,event(i,1),[1.]*4,a,False)
            a.observe(KEY,event(i,1),[1.]*4)
        for i in range(100,110):
            m.observe(KEY,event(i,0),[1.]*4,a,False)
            a.observe(KEY,event(i,0),[1.]*4)
        self.assertGreater(m.drift_events,0)
        for i in range(110,1210):
            m.observe(KEY,event(i,None,'rest'),[.5]*4,a,False)
        self.assertEqual(len(m.summaries),16)

    def test_checkpoint_legacy_and_active_stats(self):
        w=World.new(42)
        data=json.loads(w.encode())
        del data['meta']
        self.assertFalse(World.decode(json.dumps(data)).meta.enabled)
        w.environment.enabled=w.adaptive.enabled=w.meta.enabled=True
        for i in range(130):
            e=w.tick(now=i)
            self.assertFalse(e['actuation'])
            self.assertIn(e['metacognition']['strategy'],STRATEGIES)
        self.assertEqual(sum(v['ticks'] for v in w.meta.strategies.values()),130)
        self.assertEqual(w.meta.samples,w.adaptive.samples)
        copy=World.decode(w.encode())
        self.assertEqual(w.tick(now=130),copy.tick(now=130))
        self.assertEqual(w.encode(),copy.encode())

    def test_runtime_toggles_and_dialogue(self):
        with tempfile.TemporaryDirectory() as d:
            r=Runtime(Path(d)/'world.sqlite3')
            with self.assertRaises(ValueError):
                r.set_metacognition(1)
            r.set_initiative(True)
            r.set_adaptive(True)
            r.set_metacognition(True)
            r.advance(2)
            self.assertTrue(r.status()['metacognition']['last_assessment']['active'])
            self.assertIn('Strategie:',r.chat('Ce strategie ai?')['text'])
            r.set_adaptive(False)
            self.assertEqual(r.status()['metacognition']['last_assessment'],{})
            r.set_metacognition(False)
            self.assertFalse(Runtime(r.path).status()['metacognition']['enabled'])

    def test_benchmark(self):
        a=benchmark([42],100)
        self.assertEqual(a,benchmark([42],100))
        self.assertEqual(a['trajectory_ticks'],200)
        self.assertEqual(a['fixed_stream_samples'],100)
        self.assertEqual(sum(a['summary']['v6']['strategy_ticks'].values()),100)
        self.assertTrue(all(r['checkpoint_verified'] for r in a['runs']))
        self.assertEqual(stress(42,500),stress(42,500))
