import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

from adaptive_engine import State,tick
from llm_advisor import local_chat,recommend
from ros2_bridge import telemetry,fetch_telemetry
from runtime_engine import World


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def send_json(self,value):
        raw=json.dumps(value).encode()
        self.send_response(200)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path!='/api/state':
            self.send_error(404)
            return
        self.send_json(World.new(42).snapshot())

    def do_POST(self):
        if self.path!='/v1/chat/completions':
            self.send_error(404)
            return
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.last_request=body
        self.send_json({'choices':[{'message':{'content':'{"action":"rest"}'}}]})


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.server=HTTPServer(('127.0.0.1',0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join,3)
        self.addCleanup(self.server.shutdown)

    def test_real_loopback_protocol(self):
        state=State.new(42)
        before=state.encode()
        result=recommend(state,lambda ctx:local_chat(ctx,'test-double',self.server.server_port))
        self.assertEqual(result['action'],'rest')
        self.assertEqual(result['source'],'llm')
        self.assertFalse(result['executed'])
        self.assertEqual(state.encode(),before)
        self.assertEqual(self.server.last_request['model'],'test-double')

    def test_telemetry_transport(self):
        data=fetch_telemetry(self.server.server_port)
        self.assertEqual(data['mode'],'simulation')
        self.assertFalse(data['actuation'])
        self.assertEqual(data['pose']['x'],5)

    def test_telemetry_rejects_actuation(self):
        data=World.new(42).snapshot()
        data['actuation']=True
        with self.assertRaises(ValueError):
            telemetry(data)

    def test_cue_changes_policy_weights(self):
        a,b=State.new(42),State.new(42)
        with patch.object(a.rng,'choices',return_value=[None]) as first, patch.object(b.rng,'choices',return_value=[None]) as second:
            tick(a)
            tick(b,stimulus='D')
        self.assertGreater(second.call_args.kwargs['weights'][3],first.call_args.kwargs['weights'][3])
