"""v1.4–1.8: bounded local acoustic memory, episodes, feedback and goal scores."""
import math
from dataclasses import dataclass,field,asdict
from attachment_engine import unit

ACTIONS=('A','B','C','D','rest')
GOALS=('recharge','explore','exploit')
MAX_EPISODES=64
MAX_FEEDBACK=64
AUDIO_TTL=3.


@dataclass
class AcousticMemory:
    samples: int=0
    means: dict=field(default_factory=dict)
    latest: dict=field(default_factory=dict)
    pending: bool=False
    last_at: object=None

    def observe(self,features,now):
        if not isinstance(features,dict) or set(features)!={'rms','zero_crossings','peak'}:
            raise ValueError('Exactly rms, zero_crossings and peak required')
        f={k:unit(v) for k,v in features.items()}
        if f['rms']>f['peak']+1e-6:
            raise ValueError('RMS cannot exceed peak')
        self.samples+=1
        for k,v in f.items():
            previous=self.means.get(k,0.)
            self.means[k]=previous+(v-previous)/self.samples
        self.latest=f
        self.last_at=now
        self.pending=True

    def fresh(self,now):
        return self.last_at is not None and 0<=now-self.last_at<=AUDIO_TTL

    def consume(self,now):
        available=self.pending and self.fresh(now)
        self.pending=False
        return dict(self.latest) if available else None

    def stop(self):
        self.pending=False
        self.last_at=None

    def snapshot(self,now):
        return {'samples':self.samples,'means':dict(self.means),'latest':dict(self.latest),
                'status':'sampling' if self.fresh(now) else 'unknown',
                'pending':self.pending and self.fresh(now)}


@dataclass
class EpisodeMemory:
    records: list=field(default_factory=list)
    total: int=0

    def add(self,event):
        self.total+=1
        self.records.append({k:event.get(k) for k in ('step','cue','cue_source','audio','action','reward','energy','goal','social_attention','context','initiative')})
        self.records=self.records[-MAX_EPISODES:]

    def recall(self,cue=None,limit=10):
        if cue is not None and cue not in ACTIONS[:-1]:
            raise ValueError('Invalid cue')
        if type(limit) is not int or not 1<=limit<=MAX_EPISODES:
            raise ValueError('Limit must be 1..64')
        return [dict(e) for e in reversed(self.records) if cue is None or e['cue']==cue][:limit]


@dataclass
class FeedbackMemory:
    scores: dict=field(default_factory=lambda:{a:0. for a in ACTIONS})
    recent: list=field(default_factory=list)
    total: int=0
    last_step: int=0

    def apply(self,step,action,value):
        if type(step) is not int or step<=self.last_step or action not in ACTIONS or type(value) is not int or value not in (-1,1):
            raise ValueError('One explicit +1/-1 feedback per new completed tick')
        self.scores[action]=.8*self.scores[action]+.2*value
        self.total+=1
        self.last_step=step
        self.recent.append({'step':step,'action':action,'value':value})
        self.recent=self.recent[-MAX_FEEDBACK:]

    def bias(self):
        return {k:.10*v for k,v in self.scores.items()}


def choose_goal(agent):
    # Explicit bounded policy, not autonomous invention of human-like desires.
    scores={'recharge':1-agent.energy,
            'explore':.65/(1+min(agent.visits))**.5,
            'exploit':.55*max(agent.q)}
    goal=max(GOALS,key=scores.__getitem__)
    return goal,scores


def goal_bias(agent,goal):
    bias={a:0. for a in ACTIONS}
    if goal=='recharge':
        bias['rest']=.15
    elif goal=='explore':
        least=min(agent.visits)
        for i,a in enumerate(ACTIONS[:-1]):
            if agent.visits[i]==least:
                bias[a]=.10
    elif goal=='exploit':
        best=max(agent.q)
        for i,a in enumerate(ACTIONS[:-1]):
            if agent.q[i]==best:
                bias[a]=.10
    return bias


def report(snapshot):
    """Fixed truthful Romanian status; no personal inference or generated commands."""
    goal={'recharge':'refacerea energiei','explore':'explorarea','exploit':'folosirea experienței','inactive':'simulare standard'}
    g=goal.get(snapshot['goal']['selected'],'simulare standard')
    return (f"Ciclul {snapshot['step']}. Energia este {round(100*snapshot['energy'])} la sută. "
            f"Obiectivul simulat: {g}. Am înregistrat {snapshot['episodes']['total']} episoade.")
