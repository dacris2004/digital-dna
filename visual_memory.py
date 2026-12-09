"""Bounded memory of non-identifying visual features, never raw frames."""
from dataclasses import dataclass, field, asdict
from attachment_engine import unit

FEATURES = ('brightness','contrast','motion','red','green','blue','edges')
LABELS = {'A':'dark / still','B':'dark / moving','C':'bright / still','D':'bright / moving'}


def validate(features):
    if not isinstance(features,dict) or set(features)!=set(FEATURES):
        raise ValueError('Exactly seven normalized visual features required')
    return {k:unit(features[k]) for k in FEATURES}


def visual_bin(features):
    return 'ABCD'[2*int(features['brightness']>=.5)+int(features['motion']>=.04)]


@dataclass
class VisualMemory:
    latest: dict = field(default_factory=dict)
    bins: dict = field(default_factory=dict)
    total: int = 0

    def observe(self, features):
        f=validate(features)
        cue=visual_bin(f)
        b=self.bins.setdefault(cue,{'samples':0,'means':{k:0. for k in FEATURES},
                                     'consumed':0,'matches':0,'reward_sum':0.})
        b['samples']+=1
        for k in FEATURES:
            b['means'][k]+=(f[k]-b['means'][k])/b['samples']
        self.total+=1
        self.latest={'cue':cue,'features':f}
        return cue

    def outcome(self,cue,action,reward):
        b=self.bins[cue]
        b['consumed']+=1
        if cue==action and reward is not None:
            b['matches']+=1
            b['reward_sum']+=reward

    def snapshot(self):
        return {**asdict(self),'labels':LABELS.copy()}
