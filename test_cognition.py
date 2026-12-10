import json
import sqlite3
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock

from backup_world import backup
from cognition import dialogue,grounded_context,plan_route
from runtime_engine import Runtime,World
from virtual_robot import Pose
from speech_input import transcribe
from cognitive_benchmark import benchmark


class CognitiveTests(unittest.TestCase):
    def test_policy_audit_and_concepts(self):
        w=World.new(42)
        w.observe_visual(dict(brightness=.8,contrast=.2,motion=.1,red=.7,green=.6,blue=.5,edges=.1))
        w.audio.observe({'rms':.2,'peak':.3,'zero_crossings':.1},0)
        e=w.tick(now=0)
        a=w.cognition.audits[-1]
        self.assertAlmostEqual(sum(a['policy']['probabilities'].values()),1.)
        self.assertIn(e['action'],a['policy']['probabilities'])
        self.assertEqual(len(w.cognition.concepts),2)
        for i in range(1,80):
            w.tick(now=i)
        self.assertEqual(len(w.cognition.audits),32)
        self.assertEqual(w.cognition.total,80)
        other=World.decode(w.encode())
        self.assertEqual(w.tick(now=81),other.tick(now=81))
        self.assertEqual(w.encode(),other.encode())

    def test_legacy_and_no_mutation(self):
        w=World.new(42)
        d=json.loads(w.encode())
        del d['cognition']
        self.assertEqual(World.decode(json.dumps(d)).cognition.total,0)
        with tempfile.TemporaryDirectory() as tmp:
            r=Runtime(Path(tmp)/'world.sqlite3')
            r.advance(2)
            before=r.status()
            self.assertFalse(r.plan(8,8)['executed'])
            self.assertFalse(r.chat('energie')['executed'])
            self.assertEqual(before,r.status())

    def test_plan_energy_and_boundaries(self):
        p=plan_route(Pose(0,0),0.,10,10)
        self.assertTrue(p['found'])
        self.assertTrue(all(0<=x['energy']<=1 and 0<=x['x']<11 and 0<=x['y']<11 for x in p['steps']))
        self.assertEqual((p['steps'][-1]['x'],p['steps'][-1]['y']),(10,10))
        self.assertFalse(plan_route(Pose(0,0),0.,10,10,1)['found'])
        self.assertEqual(plan_route(Pose(0,0),0.,0,0)['steps'],[])
        with self.assertRaises(ValueError):
            plan_route(Pose(),.5,True,0)

    def test_dialogue(self):
        w=World.new(42)
        ctx=grounded_context(w.snapshot())
        self.assertIn('Energia',dialogue('energie',ctx)['text'])
        self.assertEqual(dialogue('salut',ctx,lambda q,c:'Salut')['source'],'llm')
        self.assertEqual(dialogue('salut',ctx,lambda q,c:None)['source'],'fallback')
        with self.assertRaises(ValueError):
            dialogue('x'*501,ctx)

    def test_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            src,dst=Path(tmp)/'a.sqlite3',Path(tmp)/'b.sqlite3'
            r=Runtime(src)
            r.advance(3)
            backup(src,dst)
            self.assertEqual(Runtime(dst).status()['step'],3)
            with self.assertRaises(ValueError):
                backup(src,dst)

    def test_transcription_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio,model=Path(tmp)/'a.wav',Path(tmp)/'model.bin'
            model.write_bytes(b'test')
            with wave.open(str(audio),'wb') as f:
                f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes(b'\x00\x00'*160)
            def fake(args,**kwargs):
                self.assertIn('ro',args)
                self.assertTrue(kwargs['check'])
                Path(args[-1]+'.txt').write_text('Ce vezi?',encoding='utf-8')
            self.assertEqual(transcribe(audio,model,runner=fake),'Ce vezi?')

    def test_benchmark(self):
        a=benchmark([42],100)
        self.assertEqual(a,benchmark([42],100))
        self.assertEqual(a['total_ticks'],100)
        self.assertTrue(a['runs'][0]['checkpoint_verified'])
