import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from persistent_memory import advance


class PersistentMemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / 'memory.sqlite3'

    def snapshot(self):
        with closing(sqlite3.connect(self.db)) as db:
            return (db.execute('SELECT * FROM agents ORDER BY id').fetchall(),
                    db.execute('SELECT * FROM experiences ORDER BY agent_id, step').fetchall())

    def test_exact_resume(self):
        advance(self.db, 'a', 97, 42, 2)
        resumed = advance(self.db, 'a', 143)
        other = self.db.with_name('continuous.sqlite3')
        self.assertEqual(resumed, advance(other, 'a', 240, 42, 2))
        with closing(sqlite3.connect(other)) as db:
            self.assertEqual(self.snapshot(), (db.execute('SELECT * FROM agents').fetchall(),
                                                db.execute('SELECT * FROM experiences ORDER BY step').fetchall()))

    def test_isolation(self):
        a = advance(self.db, 'a', 40, 42, 0)
        advance(self.db, 'b', 60, 42, 3)
        self.assertEqual(a, advance(self.db, 'a', 0))

    def test_rollback(self):
        advance(self.db, 'a', 4, 42, 0)
        before = self.snapshot()
        with patch('persistent_memory.Agent.observe', side_effect=[None, RuntimeError('failure')]):
            with self.assertRaises(RuntimeError):
                advance(self.db, 'a', 4)
        self.assertEqual(before, self.snapshot())

    def test_reject_reset(self):
        advance(self.db, 'a', 4, 42, 0)
        before = self.snapshot()
        with self.assertRaises(ValueError):
            advance(self.db, 'a', 4, 43, 1)
        self.assertEqual(before, self.snapshot())

    def test_unknown_agent(self):
        with self.assertRaises(ValueError):
            advance(self.db, 'missing', 0)

    def test_future_schema(self):
        with closing(sqlite3.connect(self.db)) as db:
            db.execute('PRAGMA user_version=99')
        with self.assertRaises(ValueError):
            advance(self.db, 'a', 0, 42, 0)


if __name__ == '__main__':
    unittest.main()
