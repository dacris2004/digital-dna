"""Bounded multimodal context and learned model of the virtual environment.

No real-world localization, person tracking, object identity, or motor control.
"""
from dataclasses import dataclass,field
from multimodal import ACTIONS
from adaptive_engine import COSTS,RECHARGE

# VOC object categories, deliberately excluding people.
OBJECTS=('aeroplane','bicycle','bird','boat','bottle','bus','car','cat','chair','cow',
         'diningtable','dog','horse','motorbike','pottedplant','sheep','sofa','train','tvmonitor')
TTL=3.
MOVES={'A':(0,-1),'B':(1,0),'C':(0,1),'D':(-1,0),'rest':(0,0)}


@dataclass
class WorldModel:
    labels: list=field(default_factory=list)
    objects_at: object=None
    objects_pending: bool=False
    object_counts: dict=field(default_factory=dict)
    object_samples: int=0
    contexts: dict=field(default_factory=dict)
    cells: dict=field(default_factory=dict)
    predictions: int=0
    model_error: float=0.
    baseline_error: float=0.
    enabled: bool=False
    last_plan: dict=field(default_factory=dict)
    last_context: object=None

    def observe_objects(self,labels,now):
        if not isinstance(labels,list) or len(labels)>len(OBJECTS) or any(type(x) is not str or x not in OBJECTS for x in labels) or len(set(labels))!=len(labels):
            raise ValueError('Expected unique allowlisted non-person object labels')
        self.labels=sorted(labels)
        self.objects_at=now
        self.objects_pending=True
        self.object_samples+=1
        for label in labels:
            self.object_counts[label]=self.object_counts.get(label,0)+1

    def stop_objects(self):
        self.objects_at=None
        self.objects_pending=False

    def object_fresh(self,now):
        return self.objects_at is not None and 0<=now-self.objects_at<=TTL

    def context(self,cue,source,audio,now):
        # Only same-tick consumed cues; no interpretation of semantic causality.
        visual=cue if source=='visual' else '-'
        acoustic='-' if audio is None else ('loud' if audio['rms']>=.15 else 'quiet')
        labels=list(self.labels) if self.objects_pending and self.object_fresh(now) else None
        self.objects_pending=False
        # Bounded 5 visual x 3 audio x 3 object states.
        objects='unknown' if labels is None else ('detected' if labels else 'none_detected')
        key=f'{visual}/{acoustic}/{objects}'
        return {'key':key,'visual':visual,'audio':acoustic,'objects':labels}

    def estimate(self,key,action):
        row=self.contexts.get(key,{}).get(action,{'n':0,'reward':0})
        return (row['reward']+1)/(row['n']+2)

    def visit(self,x,y):
        key=f'{x},{y}'
        self.cells[key]=self.cells.get(key,0)+1

    def initiative(self,agent,pose,context):
        """One bounded advisory subgoal; replanned each tick, never forces action."""
        bias={a:0. for a in ACTIONS}
        if not self.enabled:
            self.last_plan={}
            return bias
        if agent.energy<.25:
            self.last_plan={'goal':'conserve_energy','target':None,'next':'rest'}
            bias['rest']=.08
            return bias
        # Select a least-visited virtual cell; ties prefer nearest, then coordinates.
        x,y=pose.x,pose.y
        tx,ty=min(((a,b) for a in range(11) for b in range(11) if (a,b)!=(x,y)),
                  key=lambda p:(self.cells.get(f'{p[0]},{p[1]}',0),abs(p[0]-x)+abs(p[1]-y),p))
        ready=min(1.,agent.energy+RECHARGE)
        options=[]
        for i,a in enumerate(ACTIONS[:-1]):
            dx,dy=MOVES[a]
            nx,ny=x+dx,y+dy
            if COSTS[i]<=ready and 0<=nx<11 and 0<=ny<11:
                options.append((a,abs(tx-nx)+abs(ty-ny)))
                # Modest contextual prediction bonus, independent of object identity.
                bias[a]=.06*(self.estimate(context['key'],a)-.5)
        step=min(options,key=lambda p:p[1])[0] if options else 'rest'
        bias[step]+=.08
        self.last_plan={'goal':'explore_virtual_grid','target':[tx,ty],'next':step}
        return bias

    def learn(self,context,event,q_before):
        action=event['action']
        reward=event['reward']
        self.last_context=context
        self.visit(event['pose']['x'],event['pose']['y'])
        if reward is not None and action in ACTIONS[:-1]:
            key=context['key']
            prediction=self.estimate(key,action)
            self.predictions+=1
            self.model_error+=abs(reward-prediction)
            self.baseline_error+=abs(reward-q_before[ACTIONS.index(action)])
            row=self.contexts.setdefault(key,{}).setdefault(action,{'n':0,'reward':0})
            row['n']+=1
            row['reward']+=reward
        if self.last_plan:
            self.last_plan['chosen']=action
            self.last_plan['followed']=self.last_plan['next']==action
            self.last_plan['blocked']=event['pose']['blocked']

    def snapshot(self,now):
        return {'enabled':self.enabled,'object_status':'sampling' if self.object_fresh(now) else 'unknown',
                'current_labels':list(self.labels) if self.object_fresh(now) else [],
                'object_counts':dict(self.object_counts),'object_samples':self.object_samples,
                'contexts_learned':len(self.contexts),'cells':dict(self.cells),
                'last_context':self.last_context,'last_plan':dict(self.last_plan),
                'predictions':self.predictions,
                'context_mae':self.model_error/self.predictions if self.predictions else None,
                'baseline_mae':self.baseline_error/self.predictions if self.predictions else None}
