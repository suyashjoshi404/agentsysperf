import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.agent_loops.litellm_terminal_loop import LiteLLMTerminalAgentLoop
from src.replay.proxy import _turn_index


class EmptyCompletionTest(unittest.TestCase):
    def test_empty_completions_advance_replay_index(self):
        indices = []
        replies = iter([None, "", "Action: submit\nAction Input: {}"])

        def complete(messages, **kwargs):
            indices.append(_turn_index(messages))
            msg = SimpleNamespace(content=next(replies), tool_calls=[])
            choice = SimpleNamespace(message=msg, finish_reason="stop" if msg.content else "length")
            return SimpleNamespace(choices=[choice])

        loop = LiteLLMTerminalAgentLoop("stub/model", Mock(), max_turns=3)
        with patch("src.agent_loops.litellm_terminal_loop.litellm.completion", complete):
            result = loop.solve("test", "test")
        self.assertEqual(indices, [0, 1, 2])
        self.assertTrue(result.submitted)
