import tempfile
import time
import unittest
from pathlib import Path

try:
    from fastapi.testclient import TestClient
    from web_server import create_app
except ModuleNotFoundError as e:
    if e.name not in ('fastapi','httpx'):
        raise
    TestClient=None


@unittest.skipIf(TestClient is None,'Install requirements-web.txt for web integration tests')
class WebTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.client=TestClient(create_app(Path(self.tmp.name)/'test.sqlite3',interval=.02),
                               base_url='http://127.0.0.1:8765')
        self.client.__enter__()
        self.addCleanup(self.client.__exit__,None,None,None)
        self.headers={'X-DNA-Token':self.client.get('/api/session').json()['token']}

    def test_dashboard_and_step(self):
        self.assertEqual(self.client.get('/').status_code,200)
        self.assertEqual(self.client.get('/static/dashboard.js').status_code,200)
        self.assertEqual(self.client.get('/api/state').json()['step'],0)
        self.assertEqual(self.client.post('/api/step',json={'steps':5},headers=self.headers).json()['step'],5)

    def test_mutation_guards(self):
        self.assertEqual(self.client.post('/api/step',json={'steps':1}).status_code,403)
        self.assertEqual(self.client.post('/api/step',json={'steps':1},headers={**self.headers,'Origin':'http://evil.test'}).status_code,403)
        self.assertEqual(self.client.post('/api/step',json={'steps':True},headers=self.headers).status_code,422)
        self.assertEqual(self.client.get('/api/state',headers={'Host':'evil.test'}).status_code,400)

    def test_observe_and_advice(self):
        self.assertEqual(self.client.post('/api/observe',json={'brightness':.9,'contrast':0,'rms':.9,'zero_crossings':0},headers=self.headers).json()['cue'],'D')
        result=self.client.post('/api/advise',json={},headers=self.headers).json()
        self.assertFalse(result['executed'])
        self.assertEqual(self.client.post('/api/step',json={'steps':1},headers=self.headers).json()['events'][0]['cue'],'D')

    def test_websocket(self):
        with self.client.websocket_connect('ws://127.0.0.1:8765/ws',headers={'Origin':'http://127.0.0.1:8765'}) as ws:
            self.assertEqual(ws.receive_json()['mode'],'simulation')

    def test_websocket_rejects_external_origin(self):
        from starlette.websockets import WebSocketDisconnect
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect('ws://127.0.0.1:8765/ws',headers={'Origin':'http://evil.test'}):
                pass

    def test_visual_endpoint(self):
        data=dict(brightness=.8,contrast=.2,motion=.1,red=.7,green=.6,blue=.5,edges=.1)
        self.assertEqual(self.client.post('/api/vision',json=data).status_code,403)
        result=self.client.post('/api/vision',json=data,headers=self.headers)
        self.assertEqual(result.status_code,200)
        self.assertEqual(result.json()['cue'],'D')
        self.assertEqual(self.client.post('/api/vision',json={**data,'frame':'raw'},headers=self.headers).status_code,422)
        self.assertEqual(self.client.get('/api/state').json()['vision']['total'],1)
        self.assertEqual(self.client.post('/api/step',json={'steps':1},headers=self.headers).json()['events'][0]['cue_source'],'visual')

    def test_presence_endpoint(self):
        self.assertEqual(self.client.post('/api/presence',json={'detected':True}).status_code,403)
        self.assertEqual(self.client.post('/api/presence',json={'detected':1},headers=self.headers).status_code,422)
        self.assertEqual(self.client.post('/api/presence',json={'detected':True,'identity':'x'},headers=self.headers).status_code,422)
        for _ in range(2):
            r=self.client.post('/api/presence',json={'detected':True},headers=self.headers)
        self.assertEqual(r.json()['status'],'face_detected')
        self.assertEqual(self.client.get('/api/state').json()['presence']['appearances'],1)
        self.assertEqual(self.client.post('/api/presence',json={'stop':True},headers=self.headers).json()['status'],'unknown')

    def test_multimodal_endpoints(self):
        def post(path,body):
            return self.client.post(path,json=body,headers=self.headers)
        self.assertEqual(self.client.post('/api/audio',json={'rms':.1,'peak':.2,'zero_crossings':0}).status_code,403)
        self.assertEqual(post('/api/audio',{'rms':.8,'peak':.2,'zero_crossings':0}).status_code,422)
        self.assertEqual(post('/api/audio',{'rms':.2,'peak':.3,'zero_crossings':.1}).status_code,200)
        self.assertEqual(post('/api/goals',{'enabled':True}).json()['goal']['enabled'],True)
        s=post('/api/step',{'steps':1}).json()
        self.assertEqual(s['events'][0]['cue_source'],'audio')
        self.assertEqual(s['episodes']['total'],1)
        self.assertEqual(post('/api/feedback',{'step':1,'value':1}).json()['feedback']['total'],1)
        self.assertEqual(post('/api/feedback',{'step':1,'value':1}).status_code,422)
        self.assertEqual(len(self.client.get('/api/recall?cue=B').json()['episodes']),1)
        self.assertEqual(self.client.get('/api/report').json()['language'],'ro-RO')
        self.assertEqual(post('/api/audio',{'stop':True}).json()['status'],'unknown')
        self.assertEqual(post('/api/goals',{'enabled':False}).json()['goal']['selected'],'inactive')

    def test_cognition_endpoints(self):
        def post(path,body):
            return self.client.post(path,json=body,headers=self.headers)
        self.assertEqual(self.client.post('/api/chat',json={'question':'energie'}).status_code,403)
        self.assertEqual(post('/api/chat',{'question':'energie'}).json()['source'],'deterministic')
        self.assertEqual(post('/api/chat',{'question':'x'*501}).status_code,422)
        self.assertEqual(post('/api/plan',{'x':8,'y':8}).json()['executed'],False)
        self.assertEqual(post('/api/plan',{'x':11,'y':8}).status_code,422)
        s=post('/api/step',{'steps':1}).json()
        self.assertEqual(s['cognition']['total'],1)
        self.assertEqual(self.client.get('/api/state').json()['step'],1)

    def test_v4_world_and_conversation(self):
        def post(path,body):
            return self.client.post(path,json=body,headers=self.headers)
        features=dict(brightness=.8,contrast=.2,motion=.1,red=.7,green=.6,blue=.5,edges=.1)
        self.assertEqual(self.client.post('/api/scene',json={'features':features,'labels':['chair']}).status_code,403)
        self.assertEqual(post('/api/scene',{'features':features,'labels':['person']}).status_code,422)
        self.assertEqual(post('/api/scene',{'features':features,'labels':['chair']}).status_code,200)
        self.assertEqual(post('/api/initiative',{'enabled':True}).json()['environment']['enabled'],True)
        s=post('/api/step',{'steps':1}).json()
        self.assertEqual(s['events'][0]['context']['objects'],['chair'])
        self.assertEqual(post('/api/chat',{'question':'energie'}).json()['conversation_turns'],0)
        self.assertEqual(post('/api/chat',{'question':'energie','remember':True}).json()['conversation_turns'],1)
        self.assertIn('energie',post('/api/chat',{'question':'ultima întrebare','remember':True}).json()['text'])
        self.assertEqual(post('/api/chat',{'question':'ultima întrebare'}).json()['text'],'Nu am o întrebare anterioară memorată în această sesiune.')
        self.assertEqual(post('/api/conversation/clear',{}).json()['conversation_turns'],0)
        self.assertEqual(post('/api/objects',{'stop':True}).json()['object_status'],'unknown')
        self.assertEqual(post('/api/initiative',{'enabled':False}).json()['environment']['last_plan'],{})

    def test_v5_adaptive_endpoint(self):
        def post(path,body):
            return self.client.post(path,json=body,headers=self.headers)
        self.assertEqual(self.client.post('/api/adaptive',json={'enabled':True}).status_code,403)
        self.assertEqual(post('/api/adaptive',{'enabled':1}).status_code,422)
        self.assertTrue(post('/api/adaptive',{'enabled':True}).json()['adaptive']['enabled'])
        post('/api/initiative',{'enabled':True})
        s=post('/api/step',{'steps':2}).json()
        self.assertEqual(s['adaptive']['ticks'],2)
        self.assertTrue(s['adaptive']['last_plan'])
        self.assertEqual(post('/api/adaptive',{'enabled':False}).json()['adaptive']['last_plan'],{})
        self.assertFalse(self.client.get('/api/state').json()['adaptive']['enabled'])

    def test_v6_meta_endpoint(self):
        def post(path,body):
            return self.client.post(path,json=body,headers=self.headers)
        self.assertEqual(self.client.post('/api/metacognition',json={'enabled':True}).status_code,403)
        self.assertEqual(post('/api/metacognition',{'enabled':'yes'}).status_code,422)
        self.assertTrue(post('/api/metacognition',{'enabled':True}).json()['metacognition']['enabled'])
        post('/api/initiative',{'enabled':True})
        post('/api/adaptive',{'enabled':True})
        s=post('/api/step',{'steps':2}).json()
        self.assertEqual(s['version'],'6.0.0')
        self.assertEqual(s['metacognition']['ticks'],2)
        self.assertTrue(s['metacognition']['last_assessment']['active'])
        self.assertEqual(post('/api/metacognition',{'enabled':False}).json()['metacognition']['last_assessment'],{})
        self.assertFalse(self.client.get('/api/state').json()['metacognition']['enabled'])

    def test_start_pause(self):
        self.assertTrue(self.client.post('/api/control',json={'running':True},headers=self.headers).json()['running'])
        self.assertEqual(self.client.post('/api/step',json={'steps':1},headers=self.headers).status_code,409)
        deadline=time.monotonic()+2
        while self.client.get('/api/state').json()['step']==0 and time.monotonic()<deadline:
            time.sleep(.02)
        self.assertGreater(self.client.get('/api/state').json()['step'],0)
        self.assertFalse(self.client.post('/api/control',json={'running':False},headers=self.headers).json()['running'])
