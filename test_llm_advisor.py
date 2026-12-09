import unittest
from unittest.mock import patch

from adaptive_engine import State
from llm_advisor import recommend, local_chat, context, validate


class AdvisorTests(unittest.TestCase):
    def test_offline_default(self):
        state = State.new(42)
        with patch('llm_advisor.local_chat',side_effect=AssertionError('network')):
            r = recommend(state)
        self.assertEqual(r['source'],'deterministic')
        self.assertFalse(r['executed'])

    def test_valid_llm(self):
        state = State.new(42)
        before = state.encode()
        r = recommend(state,lambda ctx:'{"action":"C"}','C')
        self.assertEqual(r['action'],'C')
        self.assertEqual(r['source'],'llm')
        self.assertEqual(before,state.encode())

    def test_unaffordable(self):
        state = State.new(42)
        state.agent.energy = 0.
        r = recommend(state,lambda ctx:'{"action":"A"}')
        self.assertEqual(r['action'],'rest')
        self.assertEqual(r['source'],'fallback')

    def test_invalid_outputs(self):
        state = State.new(42)
        for raw in ('bad','{"action":"move"}','{"action":"A","extra":1}','[]'):
            self.assertEqual(recommend(state,lambda ctx:raw)['source'],'fallback')

    def test_timeout(self):
        def provider(ctx):
            raise TimeoutError('secret')
        result = recommend(State.new(42),provider)
        self.assertEqual(result['source'],'fallback')
        self.assertNotIn('secret',str(result))

    def test_context_isolated(self):
        state = State.new(42)
        state.agent.energy = 0.
        def provider(ctx):
            ctx['eligible'].append('A')
            return '{"action":"A"}'
        self.assertEqual(recommend(state,provider)['action'],'rest')

    def test_bad_port_no_network(self):
        with patch('llm_advisor.urllib.request.build_opener') as opener:
            with self.assertRaises(ValueError):
                local_chat(context(State.new(42)),'model',0)
            opener.assert_not_called()
