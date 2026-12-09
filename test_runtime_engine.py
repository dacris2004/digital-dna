import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from runtime_engine import Runtime, World


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'world.sqlite3'

    def test_exact_resume(self):
        a=Runtime(self.path)
        a.advance(97)
        a=Runtime(self.path,seed=999)
        a.advance(143)
        b=Runtime(self.path.with_name('other.sqlite3'))
        b.advance(240)
        self.assertEqual(a.status(200),b.status(200))
        with closing(sqlite3.connect(a.path)) as x, closing(sqlite3.connect(b.path)) as y:
            self.assertEqual(x.execute('SELECT * FROM world').fetchall(),y.execute('SELECT * FROM world').fetchall())
            self.assertEqual(x.execute('SELECT * FROM events ORDER BY step').fetchall(),y.execute('SELECT * FROM events ORDER BY step').fetchall())

    def test_shared_alpha(self):
        w=World.new(42)
        for _ in range(240):
            e=w.tick()
            alpha=w.society.peers['alpha']
            self.assertIs(alpha.attachment,w.state.attachment)
            self.assertEqual(alpha.energy,w.state.agent.energy)
            self.assertTrue(0<=e['energy']<=1)
        self.assertTrue(any(k.startswith('peer-') for k in w.state.attachment.bonds))
        restored=World.decode(w.encode())
        self.assertIs(restored.society.peers['alpha'].attachment,restored.state.attachment)
        self.assertEqual(w.tick(),restored.tick())

    def test_cue_persisted_consumed(self):
        a=Runtime(self.path)
        a.observe(dict(brightness=.8,contrast=.2,rms=.4,zero_crossings=.1))
        a=Runtime(self.path)
        self.assertEqual(a.status()['pending_cue'],'D')
        a.advance()
        self.assertEqual(a.status()['events'][0]['cue'],'D')
        self.assertIsNone(a.status()['pending_cue'])

    def test_rollback(self):
        a=Runtime(self.path)
        before=a.status()
        with patch('runtime_engine.World.tick',side_effect=RuntimeError('test')):
            with self.assertRaises(RuntimeError):
                a.advance()
        self.assertEqual(before,a.status())

    def test_invalid_inputs(self):
        a=Runtime(self.path)
        for n in (0,1001,True,-1):
            with self.assertRaises(ValueError):
                a.advance(n)
        with self.assertRaises(ValueError):
            a.observe(dict(brightness=2,contrast=0,rms=0,zero_crossings=0))

    def test_advisor_read_only(self):
        a=Runtime(self.path)
        before=a.status()
        result=a.advise(lambda ctx:'{"action":"rest"}')
        self.assertEqual(result['action'],'rest')
        self.assertFalse(result['executed'])
        self.assertEqual(before,a.status())

    def test_no_old_database_overwrite(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute('PRAGMA user_version=2')
        with self.assertRaises(ValueError):
            Runtime(self.path)
