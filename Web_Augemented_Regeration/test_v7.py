"""Offline tests: no API key, web requests, or installed Groq SDK required."""

import asyncio
import importlib
import json
import sys
import types
import unittest
from unittest.mock import AsyncMock, patch


class V7Tests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.create = AsyncMock()
        fake_llm = types.SimpleNamespace(
            MODEL='openai/gpt-oss-120b',
            client=types.SimpleNamespace(chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(create=self.create))),
        )
        self.agent = AsyncMock()
        self.modules = patch.dict(sys.modules, {
            'llm': fake_llm,
            'agent': types.SimpleNamespace(run_agent=self.agent),
            'citations': types.SimpleNamespace(get_cited_sources=lambda a, s: s),
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)
        for name in ('router', 'chat', 'main'):
            sys.modules.pop(name, None)
        self.router = importlib.import_module('router')
        self.chat = importlib.import_module('chat')
        self.main = importlib.import_module('main')
        self.memory = importlib.import_module('memory').ConversationMemory()

    def reply(self, **data):
        self.create.return_value = types.SimpleNamespace(choices=[
            types.SimpleNamespace(message=types.SimpleNamespace(content=json.dumps(data)))])

    def test_memory(self):
        from memory import ConversationMemory
        memory = ConversationMemory(max_turns=2)
        for i in range(3):
            memory.add_turn(str(i), 'answer')
        self.assertEqual([m['content'] for m in memory.get_history()][::2], ['1', '2'])
        memory.clear()
        self.assertEqual(memory.get_history(), [])

    def test_source_mapping_and_char_budget(self):
        from memory import ConversationMemory
        memory = ConversationMemory(max_chars=200)
        memory.add_turn('Question', 'Answer [2]', [{'id': 2, 'title': 'Docs', 'url': 'https://example.com'}])
        self.assertIn('https://example.com', memory.get_history()[-1]['content'])
        memory.add_turn('q', 'x' * 201)
        self.assertEqual(memory.get_history(), [])

    async def test_followup(self):
        self.memory.add_turn('Explain Python.', 'Python is a programming language.')
        self.reply(route='web', query='What is the latest Python release?', mode='quick', clarification='')
        result = await self.router.route_message('What is its latest version?', self.memory.get_history())
        self.assertEqual(result['query'], 'What is the latest Python release?')
        payload = json.loads(self.create.call_args.kwargs['messages'][1]['content'])
        self.assertIn('Explain Python.', str(payload['history']))

    async def test_router_invalid(self):
        self.reply(route='bogus', query='q', mode='smart', clarification='')
        self.assertEqual((await self.router.route_message('q', []))['route'], 'error')

    async def test_forced_web(self):
        self.reply(route='direct', query='q', mode='smart', clarification='')
        self.assertEqual((await self.router.route_message('q', [], 'web'))['route'], 'error')

    async def test_stream_direct(self):
        async def fake_stream():
            for text, finish in [('Hello', None), (' world', None), ('', 'stop')]:
                yield types.SimpleNamespace(choices=[types.SimpleNamespace(
                    delta=types.SimpleNamespace(content=text), finish_reason=finish)])
        self.create.return_value = fake_stream()
        await self.main.handle_message('Hi', self.memory, forced_route='direct')
        self.agent.assert_not_awaited()
        self.assertEqual(self.memory.get_history()[-1]['content'], 'Hello world')
        self.assertEqual(self.create.await_count, 1)

    async def test_web_mode_override(self):
        self.reply(route='web', query='Latest Python version', mode='smart', clarification='')
        self.agent.return_value = {'answer': 'Version X [1]', 'verified': True,
            'evidence': [{'id': 1, 'title': 'Docs', 'url': 'https://example.com'}],
            'issues': [], 'rounds': 1, 'queries': ['python'], 'verdict': 'PASS', 'timings': {}}
        await self.main.handle_message('Latest Python?', self.memory, mode='deep')
        self.agent.assert_awaited_once_with('Latest Python version', max_rounds=3)
        self.assertIn('https://example.com', self.memory.get_history()[-1]['content'])

    async def test_clarify(self):
        self.reply(route='clarify', query='', mode='quick', clarification='Which topic?')
        await self.main.handle_message('What happened?', self.memory)
        self.agent.assert_not_awaited()
        self.assertEqual(self.memory.get_history()[-1]['content'], 'Which topic?')


if __name__ == '__main__':
    unittest.main()
