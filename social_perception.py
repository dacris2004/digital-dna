"""Anonymous, bounded observation memory. No identity or emotion inference."""
import math
from dataclasses import dataclass, field, asdict

STALE_AFTER = 3.
CONFIRM_SAMPLES = 2
MAX_EVENTS = 30


@dataclass
class PresenceMemory:
    confirmed: object = None
    candidate: object = None
    streak: int = 0
    last_at: object = None
    samples: int = 0
    present_seconds: float = 0.
    appearances: int = 0
    disappearances: int = 0
    events: list = field(default_factory=list)
    attention: float = 0.

    def status(self, now):
        if self.last_at is None or now < self.last_at or now-self.last_at > STALE_AFTER:
            return 'unknown'
        if self.confirmed is None:
            return 'unknown'
        return 'face_detected' if self.confirmed else 'no_face_detected'

    def end(self, now):
        self.confirmed = None
        self.candidate = None
        self.streak = 0
        self.last_at = None
        self.attention = 0.

    def observe(self, detected, now):
        if type(detected) is not bool or not math.isfinite(now):
            raise ValueError('Boolean detection and finite timestamp required')
        prior = self.status(now)
        if self.last_at is not None and (now < self.last_at or now-self.last_at > STALE_AFTER):
            self.end(now)
        if self.last_at is not None and self.confirmed is True and detected and self.candidate is True:
            # Count only adjacent positive observations, never camera-off time.
            self.present_seconds += now-self.last_at
        self.last_at = now
        self.samples += 1
        if self.candidate is detected:
            self.streak = min(CONFIRM_SAMPLES, self.streak+1)
        else:
            self.candidate, self.streak = detected, 1
        event = None
        if self.streak >= CONFIRM_SAMPLES and self.confirmed is not detected:
            self.confirmed = detected
            event = 'face_detected' if detected else 'no_face_detected'
            if detected:
                self.appearances += 1
            elif prior == 'face_detected':
                self.disappearances += 1
            # Symmetric novelty response, not reward or attachment to people.
            self.attention = .5
            self.events.append({'sample':self.samples,'event':event})
            self.events = self.events[-MAX_EVENTS:]
        return event

    def consume_attention(self, now):
        if self.status(now) == 'unknown':
            self.attention = 0.
        value = self.attention
        self.attention = 0.
        return value

    def snapshot(self, now):
        return {'status':self.status(now),'samples':self.samples,
                'present_seconds':round(self.present_seconds,3),
                'appearances':self.appearances,'disappearances':self.disappearances,
                'attention':self.attention if self.status(now)!='unknown' else 0.,
                'events':list(self.events)}
