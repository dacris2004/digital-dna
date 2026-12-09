"""v0.5: slow associative affinity for abstract simulated peers.

No biological calibration, identity recognition, or claims of emotion.
"""
from dataclasses import dataclass, field
import math


def unit(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Expected a finite value in [0, 1]")
    return float(value)


@dataclass
class Bond:
    affinity: float = 0.
    trust: float = .5
    encounters: int = 0


@dataclass
class Attachment:
    rate: float = .035
    decay: float = .005
    bonds: dict = field(default_factory=dict)

    def __post_init__(self):
        unit(self.rate)
        unit(self.decay)

    def encounter(self, peer, reward, cooperative, mutual):
        """Learn only after a mutually accepted simulated interaction."""
        if not isinstance(peer, str) or not peer.strip():
            raise ValueError("Nonempty abstract peer ID required")
        reward = unit(reward)
        cooperative = unit(cooperative)
        if not isinstance(mutual, bool):
            raise ValueError("mutual must be boolean")
        if not mutual:
            return False
        b = self.bonds.setdefault(peer, Bond())
        b.affinity += self.rate * (reward - b.affinity)
        b.trust += self.rate * (cooperative - b.trust)
        b.encounters += 1
        return True

    def elapse(self, ticks=1):
        if type(ticks) is not int or ticks < 0:
            raise ValueError("Nonnegative integer ticks required")
        factor = (1-self.decay)**ticks
        for b in self.bonds.values():
            b.affinity *= factor
            b.trust = .5 + (b.trust-.5)*factor

    def value(self, peer):
        b = self.bonds.get(peer)
        return b.affinity*b.trust if b else 0.

    def preferred(self):
        if not self.bonds:
            return None
        values = {p: self.value(p) for p in self.bonds}
        peak = max(values.values())
        winners = [p for p,v in values.items() if abs(v-peak) <= 1e-12]
        return winners[0] if peak > 0 and len(winners) == 1 else None
