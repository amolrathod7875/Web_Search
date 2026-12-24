"""Bounded, session-only conversational memory."""

from collections import deque


class ConversationMemory:
    def __init__(self, max_turns=6, max_chars=30000):
        if max_turns < 1 or max_chars < 1:
            raise ValueError('Memory limits must be positive.')
        self.turns = deque(maxlen=max_turns)
        self.max_chars = max_chars

    def add_turn(self, question, answer, sources=()):
        # Keep source mappings so references in follow-ups are intelligible.
        if sources:
            answer += '\n\nSources from that search:\n' + '\n'.join(
                f"[{s['id']}] {s['title']} — {s['url']}" for s in sources
            )
        self.turns.append((question, answer))

    def get_history(self):
        messages = []
        remaining = self.max_chars
        for question, answer in reversed(self.turns):
            cost = len(question) + len(answer)
            if cost > remaining:
                # Keep complete turns, not arbitrarily cut messages.
                break
            messages[0:0] = [
                {'role': 'user', 'content': question},
                {'role': 'assistant', 'content': answer},
            ]
            remaining -= cost
        return messages

    def clear(self):
        self.turns.clear()
