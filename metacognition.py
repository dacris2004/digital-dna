"""v6: uncertainty proxies, prequential calibration and bounded strategy selection.

No consciousness, human inference, source-code changes or physical actions.
"""
import math
from dataclasses import dataclass,field
from adaptive_engine import COSTS,RECHARGE
from multimodal import ACTIONS
from world_model import MOVES

STRATEGIES=('recharge','information','explore','exploit')
WINDOW=64
MAX_WINDOWS=16


@dataclass
class Metacognition:
    enabled: bool=False
    samples: int=0
    ticks: int=0
    loss_sum: float=0.
    short_loss: float=.25
    long_loss: float=.25
    drift: bool=False
    drift_events: int=0
    bins: list=field(default_factory=lambda:[{'n':0,'p':0.,'y':0} for _ in range(5)])
    strategies: dict=field(default_factory=lambda:{k:{'ticks':0,'utility':.5,'reward':0,'new_cells':0,'new_pairs':0} for k in STRATEGIES})
    last_assessment: dict=field(default_factory=dict)
    last_outcome: dict=field(default_factory=dict)
    window: dict=field(default_factory=dict)
    summaries: list=field(default_factory=list)

    @staticmethod
    def assess(adaptive,key,action,q):
        forecasts,weights,p=adaptive.forecasts(key,action,q)
        n=adaptive.contexts.get(key,{}).get(action,{}).get('n',0.)
        disagreement=math.sqrt(sum(weights[k]*(forecasts[k]-p)**2 for k in forecasts))
        scarcity=1/math.sqrt(1+n)
        # Heuristic epistemic proxy, NOT a calibrated probability or confidence interval.
        uncertainty=min(1.,.75*scarcity+.25*min(1.,2*disagreement))
        return {'prediction':p,'effective_support':n,'disagreement':disagreement,
                'uncertainty':uncertainty,'insufficient':n<5}

    def choose(self,agent,pose,env,adaptive,key,base):
        active=self.enabled and env.enabled and adaptive.enabled
        ready=min(1.,agent.energy+RECHARGE)
        assessments={a:self.assess(adaptive,key,a,agent.q[i]) for i,a in enumerate(ACTIONS[:-1])}
        candidates={}
        for i,a in enumerate(ACTIONS[:-1]):
            dx,dy=MOVES[a]
            x,y=pose.x+dx,pose.y+dy
            if COSTS[i]<=ready and 0<=x<11 and 0<=y<11:
                candidates[a]=1/math.sqrt(1+env.cells.get(f'{x},{y}',0))
        scores={}
        strategy='shadow'
        suggested=None
        result=dict(base)
        if active:
            if not candidates or agent.energy<.08:
                strategy='recharge'
                scores={'recharge':1.}
            else:
                u=max(assessments[a]['uncertainty'] for a in candidates)
                p=max(assessments[a]['prediction'] for a in candidates)
                novelty=max(candidates.values())
                scores={'recharge':max(0.,(.30-agent.energy)/.30),
                        'information':.8*u+(.12 if self.drift else 0.),
                        'explore':.65*novelty,
                        'exploit':.75*p}
                # Small historical utility correction; not a counterfactual estimate.
                scores={k:v+.12*(self.strategies[k]['utility']-.5) for k,v in scores.items()}
                strategy=max(STRATEGIES,key=scores.__getitem__)
            if strategy=='recharge':
                result={a:(.20 if a=='rest' else min(base[a],0.)) for a in ACTIONS}
                suggested='rest'
            else:
                result['rest']=-.08
                for a,novelty in candidates.items():
                    info=assessments[a]
                    if strategy=='information':
                        result[a]=.35*base[a]+.18*info['uncertainty']+.03*novelty
                    elif strategy=='exploit':
                        result[a]=.25*base[a]+.18*(2*info['prediction']-1)
                    else:
                        result[a]=base[a]
                suggested=max(candidates,key=result.__getitem__)
            result={a:max(-.25,min(.25,v)) for a,v in result.items()}
        self.last_assessment={'active':active,'context':key,'strategy':strategy,'scores':scores,
                              'suggested':suggested,'actions':assessments,'eligible_in_grid':list(candidates),
                              'drift_warning':self.drift}
        return result

    def observe(self,key,event,q_before,adaptive,new_cell):
        """Evaluate before v5 updates; new_cell is computed before grid visit."""
        self.ticks+=1
        action,reward=event['action'],event['reward']
        w=self.window
        if not w:
            w.update(start=event['step'],ticks=0,n=0,loss=0.,new_cells=0,new_pairs=0)
        w['ticks']+=1
        w['new_cells']+=int(new_cell)
        self.last_outcome={'step':event['step'],'action':action,'new_cell':bool(new_cell)}
        new_pair=False
        information=0.
        if reward is not None and action in ACTIONS[:-1]:
            a=self.assess(adaptive,key,action,q_before[ACTIONS.index(action)])
            p=a['prediction']
            loss=(p-reward)**2
            new_pair=a['effective_support']==0
            information=a['uncertainty']
            self.samples+=1
            self.loss_sum+=loss
            self.short_loss=.90*self.short_loss+.10*loss
            self.long_loss=.99*self.long_loss+.01*loss
            old=self.drift
            if self.samples>=32:
                gap=self.short_loss-self.long_loss
                self.drift=gap>(.025 if old else .06)
            if self.drift and not old:
                self.drift_events+=1
            b=self.bins[min(4,int(p*5))]
            b['n']+=1;b['p']+=p;b['y']+=reward
            w['n']+=1;w['loss']+=loss;w['new_pairs']+=int(new_pair)
            self.last_outcome.update(prediction=p,reward=reward,brier=loss,
                                     uncertainty=information,new_pair=new_pair)
        strategy=self.last_assessment.get('strategy')
        if self.last_assessment.get('active') and strategy in STRATEGIES:
            s=self.strategies[strategy]
            s['ticks']+=1;s['reward']+=reward or 0
            s['new_cells']+=int(new_cell);s['new_pairs']+=int(new_pair)
            # Explicit balanced utility; measured only on actually chosen trajectories.
            utility=.40*(reward or 0)+.25*int(new_cell)+.20*information+.15*event['energy']
            s['utility']=.95*s['utility']+.05*utility
            self.last_outcome['strategy']=strategy
            self.last_outcome['followed']=self.last_assessment['suggested']==action
        if w['ticks']>=WINDOW:
            self.summaries.append({'start':w['start'],'end':event['step'],'ticks':w['ticks'],
                                   'samples':w['n'],'brier':w['loss']/w['n'] if w['n'] else None,
                                   'new_cells':w['new_cells'],'new_pairs':w['new_pairs']})
            self.summaries=self.summaries[-MAX_WINDOWS:]
            self.window={}

    def clear_assessment(self):
        self.last_assessment={}

    def snapshot(self):
        calibration=[]
        ece=0.
        for i,b in enumerate(self.bins):
            p=b['p']/b['n'] if b['n'] else None
            y=b['y']/b['n'] if b['n'] else None
            if b['n']:
                ece+=b['n']*abs(p-y)
            calibration.append({'lower':i/5,'upper':(i+1)/5,'n':b['n'],'predicted':p,'observed':y})
        return {'enabled':self.enabled,'ticks':self.ticks,'samples':self.samples,
                'brier':self.loss_sum/self.samples if self.samples else None,
                'ece':ece/self.samples if self.samples else None,'calibration':calibration,
                'short_loss':self.short_loss,'long_loss':self.long_loss,'drift_warning':self.drift,
                'drift_events':self.drift_events,'strategies':self.strategies,
                'last_assessment':self.last_assessment,'last_outcome':self.last_outcome,
                'summaries':self.summaries}
