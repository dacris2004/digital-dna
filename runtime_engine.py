"""Digital DNA 1.0: persistent synthetic organism and society, no actuation."""
import argparse
import json
import random
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from adaptive_engine import State, tick
from attachment_engine import Attachment, Bond, unit
from digital_dna import STIMULI
from llm_advisor import recommend
from perception_engine import Visual, Audio, stimulus
from society_engine import Peer, Society
from virtual_robot import Pose
from visual_memory import VisualMemory
from social_perception import PresenceMemory
from world_model import WorldModel
from adaptive_cognition import AdaptiveCognition
from metacognition import Metacognition
from cognition import Cognition, plan_route, grounded_context, dialogue
from multimodal import AcousticMemory, EpisodeMemory, FeedbackMemory, choose_goal, goal_bias, ACTIONS, report

SCHEMA = 100
MAX_BATCH = 1000
MAX_EVENTS = 200
VERSION = '6.0.0'


def rng_restore(rng, data):
    version, internal, gaussian = data
    rng.setstate((version, tuple(internal), gaussian))


@dataclass
class World:
    state: State
    society: Society
    cue: object = None
    pose: Pose = field(default_factory=Pose)
    vision: VisualMemory = field(default_factory=VisualMemory)
    visual_pending: bool = False
    presence: PresenceMemory = field(default_factory=PresenceMemory)
    audio: AcousticMemory = field(default_factory=AcousticMemory)
    episodes: EpisodeMemory = field(default_factory=EpisodeMemory)
    feedback: FeedbackMemory = field(default_factory=FeedbackMemory)
    goals_enabled: bool = False
    last_goal: dict = field(default_factory=lambda:{'selected':'inactive','scores':{}})
    cognition: Cognition = field(default_factory=Cognition)
    environment: WorldModel = field(default_factory=WorldModel)
    adaptive: AdaptiveCognition = field(default_factory=AdaptiveCognition)
    meta: Metacognition = field(default_factory=Metacognition)

    @classmethod
    def new(cls, seed, peers=4):
        if type(seed) is not int or type(peers) is not int or not 2 <= peers <= 20:
            raise ValueError('Integer seed and 2..20 total peers required')
        state = State.new(seed)
        rng = random.Random(seed)
        members = [Peer('alpha', .65, attachment=state.attachment)]
        members += [Peer(f'peer-{i}', rng.uniform(.35,.85)) for i in range(1,peers)]
        return cls(state, Society(members, rng.getrandbits(64)))

    def encode(self):
        peers = [{'name':p.name,'openness':p.openness,'energy':p.energy,
                  'attachment':None if p.name=='alpha' else asdict(p.attachment)}
                 for p in self.society.peers.values()]
        return json.dumps({'state':json.loads(self.state.encode()),'peers':peers,
                           'social_rng':self.society.rng.getstate(),'social_step':self.society.step,
                           'cue':self.cue,'pose':asdict(self.pose),'vision':asdict(self.vision),'visual_pending':self.visual_pending,'presence':asdict(self.presence),'audio':asdict(self.audio),'episodes':asdict(self.episodes),'feedback':asdict(self.feedback),'goals_enabled':self.goals_enabled,'last_goal':self.last_goal,'cognition':asdict(self.cognition),'environment':asdict(self.environment),'adaptive':asdict(self.adaptive),'meta':asdict(self.meta)},sort_keys=True,allow_nan=False)

    @classmethod
    def decode(cls, payload):
        data = json.loads(payload)
        state = State.decode(json.dumps(data['state']))
        peers = []
        for p in data['peers']:
            if p['name']=='alpha':
                a = state.attachment
            else:
                d = p['attachment']
                a = Attachment(d['rate'],d['decay'],{k:Bond(**v) for k,v in d['bonds'].items()})
            peers.append(Peer(p['name'],p['openness'],p['energy'],a))
        society = Society(peers,0)
        rng_restore(society.rng,data['social_rng'])
        society.step = data['social_step']
        return cls(state,society,data['cue'],Pose(**data['pose']),
                   VisualMemory(**data.get('vision',{})),data.get('visual_pending',False),PresenceMemory(**data.get('presence',{})),
                   AcousticMemory(**data.get('audio',{})),EpisodeMemory(**data.get('episodes',{})),
                   FeedbackMemory(**data.get('feedback',{})),data.get('goals_enabled',False),data.get('last_goal',{'selected':'inactive','scores':{}}),Cognition(**data.get('cognition',{})),WorldModel(**data.get('environment',{})),AdaptiveCognition(**data.get('adaptive',{})),Metacognition(**data.get('meta',{})))

    def observe(self, features):
        if not isinstance(features,dict) or set(features)!={'brightness','contrast','rms','zero_crossings'}:
            raise ValueError('Exactly four normalized features required')
        v = Visual(unit(features['brightness']),unit(features['contrast']))
        a = Audio(unit(features['rms']),unit(features['zero_crossings']))
        self.cue = stimulus(v,a)
        self.visual_pending = False
        return self.cue

    def observe_visual(self,features):
        self.cue = self.vision.observe(features)
        self.visual_pending = True
        return self.cue

    def tick(self, now=None, enable_attention=True):
        if now is None:
            now=time.time()
        cue = self.cue
        visual = self.visual_pending
        self.cue = None
        self.visual_pending = False
        attention=self.presence.consume_attention(now)
        if not enable_attention:
            attention=0.
        audio=self.audio.consume(now)
        source='visual' if visual else ('synthetic' if cue else None)
        # Audio-only cue if there is no pending visual/manual observation.
        if audio is not None and cue is None:
            cue='B' if audio['rms']>=.15 else 'A'
            source='audio'
        bias=self.feedback.bias()
        selected,scores=choose_goal(self.state.agent) if self.goals_enabled else ('inactive',{})
        if self.goals_enabled:
            extra=goal_bias(self.state.agent,selected)
            bias={k:bias[k]+extra[k] for k in ACTIONS}
        self.last_goal={'selected':selected,'scores':scores}
        context=self.environment.context(cue,source,audio,now)
        q_before=list(self.state.agent.q)
        adaptive_bias=self.adaptive.plan(self.state.agent,self.pose,self.environment,context['key'])
        if self.adaptive.enabled and self.environment.enabled:
            self.environment.last_plan=dict(self.adaptive.last_plan)
            extra=adaptive_bias
        else:
            extra=self.environment.initiative(self.state.agent,self.pose,context)
        extra=self.meta.choose(self.state.agent,self.pose,self.environment,self.adaptive,context['key'],extra)
        if self.meta.last_assessment['active']:
            self.environment.last_plan={'goal':self.meta.last_assessment['strategy'],'target':self.adaptive.target,'next':self.meta.last_assessment['suggested']}
        bias={k:max(-.25,min(.25,bias[k]+extra[k])) for k in ACTIONS}
        event = tick(self.state,stimulus=cue,attention=attention,action_bias=bias)
        if visual:
            self.vision.outcome(cue,event['action'],event['reward'])
        self.pose.advance(event['action'])
        alpha = self.society.peers['alpha']
        alpha.energy = self.state.agent.energy
        # Alpha shares energy and attachment; no double recharge or decay.
        social = self.society.tick(prepared=('alpha',))
        self.state.agent.energy = alpha.energy
        result={'step':self.state.step,'cue':cue,'cue_source':source,'audio':audio,'goal':selected,'action':event['action'],
                'reward':event['reward'],'target':event['target'],'social_attention':attention,
                'energy':alpha.energy,'social':social,'pose':asdict(self.pose),'actuation':False}
        self.cognition.observe(result,event['policy'])
        new_cell=f'{self.pose.x},{self.pose.y}' not in self.environment.cells
        self.meta.observe(context['key'],result,q_before,self.adaptive,new_cell)
        self.environment.learn(context,result,q_before)
        self.adaptive.observe(context['key'],result,q_before)
        result['context']=context
        result['initiative']=dict(self.environment.last_plan)
        result['adaptive_prediction']=dict(self.adaptive.last_prediction)
        result['metacognition']=dict(self.meta.last_outcome)
        self.episodes.add(result)
        return result

    def snapshot(self):
        a = self.state.agent
        return {'version':VERSION,'mode':'simulation','step':self.state.step,
                'dna':asdict(a.dna),'energy':a.energy,'dopamine':a.dopamine,
                'stress':a.stress,'q':list(a.q),'visits':list(a.visits),
                'affinity':{s:self.state.attachment.value(s) for s in STIMULI},
                'curiosity':[a.dna.curiosity_gain/(1+n)**.5 for n in a.visits],
                'pending_cue':self.cue,'vision':self.vision.snapshot(),'presence':self.presence.snapshot(time.time()),'society':self.society.summary(),'pose':asdict(self.pose),
                'advisor':recommend(self.state,stimulus=self.cue),'audio':self.audio.snapshot(time.time()),
                'episodes':{'total':self.episodes.total,'recent':self.episodes.recall(limit=5)},
                'feedback':asdict(self.feedback),'cognition':self.cognition.snapshot(),'environment':self.environment.snapshot(time.time()),'adaptive':self.adaptive.snapshot(),'metacognition':self.meta.snapshot(),'goal':{**self.last_goal,'enabled':self.goals_enabled},'actuation':False}


class Runtime:
    """One named world per DB. Each mutation is a SQLite transaction."""
    def __init__(self,path,seed=42,peers=4):
        self.path = str(path)
        with self.transaction() as db:
            if db.execute('SELECT 1 FROM world WHERE id=1').fetchone() is None:
                db.execute('INSERT INTO world VALUES (1,?)',(World.new(seed,peers).encode(),))

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.path,timeout=10)) as db:
            db.execute('BEGIN IMMEDIATE')
            with db:
                version=db.execute('PRAGMA user_version').fetchone()[0]
                if version not in (0,SCHEMA):
                    raise ValueError('Use a new v1.0 SQLite database; earlier schemas are untouched')
                if version==0:
                    db.execute('CREATE TABLE world (id INTEGER PRIMARY KEY CHECK(id=1), state TEXT NOT NULL)')
                    db.execute('CREATE TABLE events (step INTEGER PRIMARY KEY, payload TEXT NOT NULL)')
                    db.execute(f'PRAGMA user_version={SCHEMA}')
                yield db

    @staticmethod
    def load(db):
        return World.decode(db.execute('SELECT state FROM world WHERE id=1').fetchone()[0])

    @staticmethod
    def save(db,world):
        db.execute('UPDATE world SET state=? WHERE id=1',(world.encode(),))

    def advance(self,steps=1):
        if type(steps) is not int or not 1<=steps<=MAX_BATCH:
            raise ValueError('Steps must be an integer in 1..1000')
        with self.transaction() as db:
            world=self.load(db)
            for _ in range(steps):
                event=world.tick()
                db.execute('INSERT INTO events VALUES (?,?)',(world.state.step,json.dumps(event,allow_nan=False)))
            self.save(db,world)
            return world.snapshot()

    def observe(self,features):
        with self.transaction() as db:
            world=self.load(db)
            cue=world.observe(features)
            self.save(db,world)
            return {'cue':cue,'applies_to':'next_tick'}

    def observe_visual(self,features):
        with self.transaction() as db:
            world=self.load(db)
            cue=world.observe_visual(features)
            self.save(db,world)
            return {'cue':cue,'applies_to':'next_tick','samples':world.vision.total}

    def observe_presence(self,body):
        if not isinstance(body,dict) or (set(body)!={'detected'} and body!={'stop':True}):
            raise ValueError('Expected boolean detected or stop=true')
        if 'stop' in body and body['stop'] is not True:
            raise ValueError('stop must be true')
        with self.transaction() as db:
            world=self.load(db)
            now=time.time()
            if 'stop' in body:
                world.presence.end(now)
            else:
                world.presence.observe(body['detected'],now)
            self.save(db,world)
            return world.presence.snapshot(now)

    def observe_audio(self,body):
        with self.transaction() as db:
            world=self.load(db)
            now=time.time()
            if isinstance(body,dict) and set(body)=={'stop'} and body['stop'] is True:
                world.audio.stop()
            else:
                world.audio.observe(body,now)
            self.save(db,world)
            return world.audio.snapshot(now)

    def observe_scene(self,body):
        if not isinstance(body,dict) or set(body)!={'features','labels'}:
            raise ValueError('Expected visual features and object labels')
        with self.transaction() as db:
            world=self.load(db)
            world.environment.observe_objects(body['labels'],time.time())
            cue=world.observe_visual(body['features'])
            self.save(db,world)
            return {'cue':cue,'applies_to':'next_tick','samples':world.vision.total}

    def observe_objects(self,body):
        if not isinstance(body,dict) or (set(body)!={'labels'} and body!={'stop':True}):
            raise ValueError('Expected labels or stop=true')
        with self.transaction() as db:
            world=self.load(db)
            now=time.time()
            if 'stop' in body:
                if body['stop'] is not True:
                    raise ValueError('Expected stop=true')
                world.environment.stop_objects()
            else:
                world.environment.observe_objects(body['labels'],now)
            self.save(db,world)
            return world.environment.snapshot(now)

    def set_metacognition(self,enabled):
        if type(enabled) is not bool:
            raise ValueError('Expected boolean enabled')
        with self.transaction() as db:
            world=self.load(db)
            world.meta.enabled=enabled
            world.meta.clear_assessment()
            if not enabled:
                world.environment.last_plan={}
            self.save(db,world)
            return world.snapshot()

    def set_adaptive(self,enabled):
        if type(enabled) is not bool:
            raise ValueError('Expected boolean enabled')
        with self.transaction() as db:
            world=self.load(db)
            world.adaptive.enabled=enabled
            if not enabled:
                world.adaptive.target=None
                world.adaptive.target_age=0
                world.adaptive.last_plan={}
                world.environment.last_plan={}
                world.meta.clear_assessment()
            self.save(db,world)
            return world.snapshot()

    def set_initiative(self,enabled):
        if type(enabled) is not bool:
            raise ValueError('Expected boolean enabled')
        with self.transaction() as db:
            world=self.load(db)
            world.environment.enabled=enabled
            if not enabled:
                world.environment.last_plan={}
                world.adaptive.target=None
                world.adaptive.target_age=0
                world.adaptive.last_plan={}
                world.meta.clear_assessment()
            self.save(db,world)
            return world.snapshot()

    def set_goals(self,enabled):
        if type(enabled) is not bool:
            raise ValueError('Expected boolean enabled')
        with self.transaction() as db:
            world=self.load(db)
            world.goals_enabled=enabled
            if not enabled:
                world.last_goal={'selected':'inactive','scores':{}}
            self.save(db,world)
            return world.snapshot()

    def give_feedback(self,step,value):
        if type(step) is not int or type(value) is not int or value not in (-1,1):
            raise ValueError('Expected integer step and value +1/-1')
        with self.transaction() as db:
            world=self.load(db)
            if step!=world.state.step or step<1:
                raise ValueError('Feedback must refer to the current completed tick')
            row=db.execute('SELECT payload FROM events WHERE step=?',(step,)).fetchone()
            if row is None:
                raise ValueError('Tick not found')
            action=json.loads(row[0])['action']
            world.feedback.apply(step,action,value)
            self.save(db,world)
            return asdict(world.feedback)

    def recall(self,cue=None,limit=10):
        with self.transaction() as db:
            return self.load(db).episodes.recall(cue,limit)

    def status(self,limit=20):
        if type(limit) is not int or not 0<=limit<=MAX_EVENTS:
            raise ValueError('Event limit 0..200 required')
        with self.transaction() as db:
            result=self.load(db).snapshot()
            result['events']=[json.loads(r[0]) for r in db.execute('SELECT payload FROM events ORDER BY step DESC LIMIT ?',(limit,))]
            return result

    def plan(self,x,y,horizon=40):
        with self.transaction() as db:
            world=self.load(db)
        return {'step':world.state.step,**plan_route(world.pose,world.state.agent.energy,x,y,horizon)}

    def chat(self,question,provider=None,history=None):
        with self.transaction() as db:
            world=self.load(db)
            ctx=grounded_context(world.snapshot())
        if history:
            ctx['conversation']=history
        return dialogue(question,ctx,provider)

    def advise(self,provider=None):
        with self.transaction() as db:
            world=self.load(db)
        # No external request while holding the SQLite lock.
        result=recommend(world.state,provider,world.cue)
        return {'step':world.state.step,**result}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,default=Path('world.sqlite3'))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--peers',type=int,default=4)
    p.add_argument('--steps',type=int,default=0)
    a=p.parse_args()
    runtime=Runtime(a.db,a.seed,a.peers)
    if a.steps:
        runtime.advance(a.steps)
    print(json.dumps(runtime.status(),indent=2))


if __name__=='__main__':
    main()
