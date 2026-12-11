"""Explicit opt-in conversation context, RAM-only, bounded to six turns."""
from dataclasses import dataclass,field

MAX_TURNS=6


@dataclass
class ConversationMemory:
    turns:list=field(default_factory=list)

    def history(self):
        return [dict(t) for t in self.turns]

    def append(self,question,result):
        self.turns.append({'question':question.strip()[:500],
                           'answer':result['text'][:1500],
                           'source':result['source'],'step':result['step']})
        self.turns=self.turns[-MAX_TURNS:]

    def clear(self):
        self.turns.clear()
