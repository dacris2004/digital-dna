"""Bounded semantic summaries, decision audit and read-only virtual planning."""
import math
from collections import deque
from dataclasses import dataclass,field,asdict
from adaptive_engine import COSTS, RECHARGE
from multimodal import ACTIONS

CONCEPTS={'A':'dark/still scene','B':'dark/moving scene','C':'bright/still scene','D':'bright/moving scene'}
MAX_AUDIT=32


@dataclass
class Cognition:
    concepts: dict=field(default_factory=dict)
    audits: list=field(default_factory=list)
    total: int=0
    reward_count: int=0
    absolute_error: float=0.

    def observe(self,event,policy):
        tags=[]
        cue=event['cue']
        if event['cue_source']=='visual' and cue in CONCEPTS:
            tags.append(CONCEPTS[cue])
        if event['audio'] is not None:
            tags.append('higher acoustic level' if event['audio']['rms']>=.15 else 'lower acoustic level')
        for tag in tags:
            item=self.concepts.setdefault(tag,{'count':0,'last_step':0})
            item['count']+=1
            item['last_step']=event['step']
        reward=event['reward']
        error=None
        predicted=policy['expected_reward']
        if reward is not None:
            error=reward-predicted
            self.reward_count+=1
            self.absolute_error+=abs(error)
        self.total+=1
        self.audits.append({'step':event['step'],'action':event['action'],
                            'goal':event['goal'],'cue':cue,'policy':policy,
                            'reward':reward,'prediction_error':error,
                            'blocked':event['pose']['blocked']})
        self.audits=self.audits[-MAX_AUDIT:]

    def snapshot(self):
        return {'concepts':self.concepts,'total':self.total,
                'mean_absolute_prediction_error':self.absolute_error/self.reward_count if self.reward_count else None,
                'reward_count':self.reward_count,'last_decision':self.audits[-1] if self.audits else None}


def plan_route(pose,energy,target_x,target_y,horizon=40):
    """Shortest feasible grid path including recharge ticks, ignoring social costs.

    Uses integer centi-energy, conservatively rounded down initially. Preview only.
    """
    if any(type(x) is not int or not 0<=x<11 for x in (target_x,target_y)):
        raise ValueError('Target coordinates must be integers 0..10')
    if type(horizon) is not int or not 1<=horizon<=40:
        raise ValueError('Horizon must be 1..40')
    if not isinstance(energy,(int,float)) or not math.isfinite(energy) or not 0<=energy<=1:
        raise ValueError('Invalid energy')
    start=(pose.x,pose.y,math.floor(100*energy))
    directions=((0,-1),(1,0),(0,1),(-1,0),(0,0))
    costs=tuple(round(c*100) for c in COSTS)+(0,)
    queue=deque([(start,[])])
    seen={start}
    while queue:
        (x,y,e),path=queue.popleft()
        if (x,y)==(target_x,target_y):
            return {'found':True,'steps':path,'remaining_energy':e/100,
                    'executed':False,'assumptions':'virtual grid; no social costs or stochastic choices'}
        if len(path)>=horizon:
            continue
        ready=min(100,e+round(RECHARGE*100))
        for a,(dx,dy),cost in zip(ACTIONS,directions,costs):
            nx,ny=x+dx,y+dy
            if ready<cost or not (0<=nx<11 and 0<=ny<11):
                continue
            node=(nx,ny,ready-cost)
            if node not in seen:
                seen.add(node)
                queue.append((node,path+[{'action':a,'x':nx,'y':ny,'energy':node[2]/100}]))
    return {'found':False,'steps':[],'executed':False,'assumptions':'virtual grid; no social costs or stochastic choices'}


def grounded_context(snapshot):
    """Small allowlisted numerical context; no personal observations or raw data."""
    c=snapshot['cognition']
    return {'step':snapshot['step'],'energy':snapshot['energy'],'q':snapshot['q'],
            'goal':snapshot['goal']['selected'],'pose':snapshot['pose'],
            'concepts':c['concepts'],'last_decision':c['last_decision'],
            'episodes':snapshot['episodes']['total'],'feedback_count':snapshot['feedback']['total'],
            'environment':{k:snapshot.get('environment',{}).get(k) for k in ('current_labels','object_status','object_counts','contexts_learned','last_plan')},
            'metacognition':{k:snapshot.get('metacognition',{}).get(k) for k in ('samples','brier','ece','drift_warning','last_assessment')},
            'mode':'simulation'}


def answer_local(question,ctx):
    q=question.casefold()
    if any(x in q for x in ('ultima întrebare','ultima intrebare','ce te-am întrebat','ce te-am intrebat')):
        history=ctx.get('conversation',[])
        return ('Întrebarea anterioară: '+history[-1]['question']) if history else 'Nu am o întrebare anterioară memorată în această sesiune.'
    if any(x in q for x in ('obiecte','object')):
        env=ctx.get('environment',{})
        labels=env.get('current_labels') or []
        if env.get('object_status')!='sampling':
            return 'Nu am detecții recente de obiecte. Pornește detectorul semantic.'
        return ('Categorii detectate: '+', '.join(labels)) if labels else 'Detectorul nu a raportat obiecte în ultimul cadru.'
    if any(x in q for x in ('incertitud','sigur','uncertainty','strategie')):
        m=ctx.get('metacognition',{})
        a=m.get('last_assessment') or {}
        if not a:
            return 'Nu am încă o evaluare a incertitudinii. Pornește simularea.'
        insufficient=[k for k,v in a['actions'].items() if v['insufficient']]
        return ('Strategie: '+a['strategy']+'. Dovezi contextuale insuficiente pentru: '+(', '.join(insufficient) or 'niciuna dintre acțiunile A-D')+'. Indicii sunt euristici, nu certitudini.')
    if any(x in q for x in ('de ce','decizie','decision','why')):
        d=ctx['last_decision']
        if not d:
            return 'Nu am încă o decizie auditată. Pornește simularea.'
        policy=d['policy']
        p=policy['probabilities'][d['action']]
        return (f"La ciclul {d['step']} am ales {d['action']}, cu probabilitatea {p:.1%}. "
                f"Obiectiv: {d['goal']}. Politica este probabilistică; nu este o justificare umană.")
    if any(x in q for x in ('vezi','văzut','mediu','concept','see')):
        if not ctx['concepts']:
            return 'Nu am încă observații semantice consumate în simulare.'
        return 'Categorii observate: '+ '; '.join(f"{k}: {v['count']}" for k,v in sorted(ctx['concepts'].items()))+'. Sunt categorii de semnal, nu obiecte identificate.'
    if any(x in q for x in ('memorie','aminte','experien','memory')):
        return f"Am {ctx['episodes']} episoade înregistrate după introducerea memoriei episodice."
    if any(x in q for x in ('obiectiv','goal','scop')):
        return f"Obiectivul simulat curent este {ctx['goal']}. Categoriile sunt predefinite."
    if any(x in q for x in ('energie','stare','status','energy','simți','simti')):
        return f"Ciclul {ctx['step']}. Energia simulată este {ctx['energy']:.1%}. Nu am stări emoționale demonstrate."
    return 'Mod local fără LLM: pot răspunde despre stare, energie, obiectiv, memorie, observații și ultima decizie.'


def dialogue(question,ctx,provider=None):
    if not isinstance(question,str) or not 1<=len(question.strip())<=500:
        raise ValueError('Question must contain 1..500 characters')
    if any(ord(c)<32 and c not in '\n\t' for c in question):
        raise ValueError('Invalid control character')
    fallback=answer_local(question,ctx)
    if provider is None:
        return {'text':fallback,'source':'deterministic','step':ctx['step'],'executed':False}
    try:
        # Provider receives a detached, allowlisted snapshot; no tools.
        import json
        raw=provider(question,json.loads(json.dumps(ctx,allow_nan=False)))
        if not isinstance(raw,str) or not 1<=len(raw.strip())<=1500:
            raise ValueError('Invalid dialogue response')
        return {'text':raw.strip(),'source':'llm','step':ctx['step'],'executed':False}
    except (OSError,ValueError,TypeError,KeyError,IndexError):
        return {'text':fallback,'source':'fallback','step':ctx['step'],'executed':False}
