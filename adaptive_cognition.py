"""v5: bounded prequential ensemble, consolidation and virtual exploration.

All learning is from synthetic rewards, not human traits or real-world actions.
"""
import math
from dataclasses import dataclass,field
from adaptive_engine import COSTS,RECHARGE
from multimodal import ACTIONS
from world_model import MOVES

EXPERTS=('q','fast','slow','context')
WINDOW=64
MAX_SUMMARIES=16


@dataclass
class AdaptiveCognition:
    enabled: bool=False
    actions: dict=field(default_factory=dict)
    contexts: dict=field(default_factory=dict)
    losses: dict=field(default_factory=lambda:{k:.25 for k in EXPERTS})
    totals: dict=field(default_factory=lambda:{k:0. for k in EXPERTS+('ensemble',)})
    samples: int=0
    ticks: int=0
    summaries: list=field(default_factory=list)
    window: dict=field(default_factory=dict)
    target: object=None
    target_age: int=0
    last_prediction: dict=field(default_factory=dict)
    last_plan: dict=field(default_factory=dict)

    def forecasts(self,key,action,q):
        a=self.actions.get(action,{'n':0,'sum':0,'fast':.5})
        c=self.contexts.get(key,{}).get(action,{'n':0,'sum':0})
        slow=(a['sum']+1)/(a['n']+2)
        # Shrink sparse contextual evidence toward the fast global estimate.
        pred={'q':q,'fast':a['fast'],'slow':slow,
              'context':(c['sum']+8*a['fast'])/(c['n']+8)}
        w={k:math.exp(-8*self.losses[k]) for k in EXPERTS}
        total=sum(w.values())
        w={k:v/total for k,v in w.items()}
        return pred,w,sum(w[k]*pred[k] for k in EXPERTS)

    def plan(self,agent,pose,env,key):
        """Stable virtual target, local novelty and bounded directional bias."""
        bias={a:0. for a in ACTIONS}
        self.last_plan={}
        x,y=pose.x,pose.y
        if not self.enabled or not env.enabled:
            self.target=None
            self.target_age=0
            return bias
        if self.target is None or list(self.target)==[x,y] or self.target_age>=24:
            tx,ty=min(((a,b) for a in range(11) for b in range(11) if (a,b)!=(x,y)),
                      key=lambda p:(env.cells.get(f'{p[0]},{p[1]}',0),
                                    abs(p[0]-x)+abs(p[1]-y),p))
            self.target=[tx,ty]
            self.target_age=0
        self.target_age+=1
        tx,ty=self.target
        ready=min(1.,agent.energy+RECHARGE)
        distance=abs(tx-x)+abs(ty-y)
        candidates={}
        for i,a in enumerate(ACTIONS[:-1]):
            dx,dy=MOVES[a]
            nx,ny=x+dx,y+dy
            if not (0<=nx<11 and 0<=ny<11):
                bias[a]=-.25
                continue
            if COSTS[i]>ready:
                continue
            novelty=1/math.sqrt(1+env.cells.get(f'{nx},{ny}',0))
            progress=distance-abs(tx-nx)-abs(ty-ny)
            _,_,prediction=self.forecasts(key,a,agent.q[i])
            candidates[a]=.12*novelty+.09*progress+.04*(prediction-.5)
            bias[a]=candidates[a]
        if not candidates:
            bias['rest']=.15
        else:
            bias['rest']=-.08
        suggested=max(candidates,key=candidates.get) if candidates else 'rest'
        self.last_plan={'goal':'explore_virtual_grid' if candidates else 'recharge',
                        'target':list(self.target),'next':suggested,'target_age':self.target_age}
        return bias

    def observe(self,key,event,q_before):
        action,reward=event['action'],event['reward']
        self.ticks+=1
        w=self.window
        if not w:
            w.update(start=event['step'],ticks=0,nonrest=0,reward=0,energy_sum=0.,blocked=0,
                     ensemble_brier_sum=0.)
        w['ticks']+=1
        w['energy_sum']+=event['energy']
        w['blocked']+=int(event['pose']['blocked'])
        self.last_prediction={}
        if reward is not None and action in ACTIONS[:-1]:
            pred,weights,estimate=self.forecasts(key,action,q_before[ACTIONS.index(action)])
            error=(estimate-reward)**2
            self.samples+=1
            self.totals['ensemble']+=error
            for k in EXPERTS:
                loss=(pred[k]-reward)**2
                self.totals[k]+=loss
                self.losses[k]=.96*self.losses[k]+.04*loss
            a=self.actions.setdefault(action,{'n':0,'sum':0,'fast':.5})
            a['n']+=1
            a['sum']+=reward
            a['fast']=.85*a['fast']+.15*reward
            # Discount older contextual evidence to respond to reward changes.
            c=self.contexts.setdefault(key,{}).setdefault(action,{'n':0.,'sum':0.})
            c['n']=.97*c['n']+1
            c['sum']=.97*c['sum']+reward
            self.last_prediction={'step':event['step'],'action':action,'estimate':estimate,
                                  'experts':pred,'weights':weights,'reward':reward,'brier':error}
            w['nonrest']+=1
            w['reward']+=reward
            w['ensemble_brier_sum']+=error
        if self.last_plan:
            self.last_plan['chosen']=action
            self.last_plan['followed']=self.last_plan['next']==action
        if w['ticks']>=WINDOW:
            self.summaries.append({'start':w['start'],'end':event['step'],'ticks':w['ticks'],
                'reward_per_tick':w['reward']/w['ticks'],'mean_energy':w['energy_sum']/w['ticks'],
                'blocked':w['blocked'],'nonrest':w['nonrest'],
                'ensemble_brier':w['ensemble_brier_sum']/w['nonrest'] if w['nonrest'] else None})
            self.summaries=self.summaries[-MAX_SUMMARIES:]
            self.window={}

    def snapshot(self):
        return {'enabled':self.enabled,'ticks':self.ticks,'samples':self.samples,
                'brier':{k:v/self.samples if self.samples else None for k,v in self.totals.items()},
                'last_prediction':self.last_prediction,'last_plan':self.last_plan,
                'summaries':list(self.summaries),'pending_window_ticks':self.window.get('ticks',0),
                'contexts':len(self.contexts)}
