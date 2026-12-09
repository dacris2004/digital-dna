import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from adaptive_engine import State, tick, advance


class AdaptiveTests(unittest.TestCase):
    def test_energy_and_switch(self):
        s = State.new(42)
        events = [tick(s) for _ in range(240)]
        self.assertTrue(all(0 <= e['energy'] <= 1 for e in events))
        self.assertEqual(events[119]['target'],'A')
        self.assertEqual(events[120]['target'],'C')
        self.assertTrue(any(e['action']=='rest' for e in events))

    def test_exact_checkpoint(self):
        s = State.new(42)
        for _ in range(97):
            tick(s)
        restored = State.decode(s.encode())
        self.assertEqual([tick(s) for _ in range(143)],
                         [tick(restored) for _ in range(143)])
        self.assertEqual(s.encode(),restored.encode())

    def test_sqlite_resume(self):
        with tempfile.TemporaryDirectory() as d:
            a,b = Path(d)/'a.sqlite3',Path(d)/'b.sqlite3'
            advance(a,'x',97,42)
            self.assertEqual(advance(a,'x',143),advance(b,'x',240,42))
            with closing(sqlite3.connect(a)) as da, closing(sqlite3.connect(b)) as db:
                for table in ('adaptive_agents','adaptive_events'):
                    self.assertEqual(da.execute('SELECT * FROM '+table+' ORDER BY 1,2').fetchall(),
                                     db.execute('SELECT * FROM '+table+' ORDER BY 1,2').fetchall())

    def test_rollback(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'a.sqlite3'
            before = advance(path,'x',5,42)
            with patch('adaptive_engine.tick',side_effect=RuntimeError('test')):
                with self.assertRaises(RuntimeError):
                    advance(path,'x',2)
            self.assertEqual(before,advance(path,'x',0))

    def test_reject_legacy_schema(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'a.sqlite3'
            with closing(sqlite3.connect(path)) as db:
                db.execute('PRAGMA user_version=1')
            with self.assertRaises(ValueError):
                advance(path,'x',0,42)
