import io
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock

from voice_turn import validate_wav,transcribe_turn,MAX_WAV_BYTES

try:
    from fastapi.testclient import TestClient
    from web_server import create_app
except ModuleNotFoundError as e:
    if e.name not in ('fastapi','httpx'):
        raise
    TestClient=None


def wav_bytes(n=8000,rate=16000,silent=False):
    buffer=io.BytesIO()
    with wave.open(buffer,'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((b'\x00\x00' if silent else b'\x01\x00')*n)
    return buffer.getvalue()


class VoiceTests(unittest.TestCase):
    def test_validation(self):
        self.assertEqual(validate_wav(wav_bytes()),.5)
        for raw in (b'',wav_bytes(rate=8000),wav_bytes(n=100),wav_bytes(silent=True),wav_bytes()[:-2],b'x'*(MAX_WAV_BYTES+1)):
            with self.assertRaises(ValueError):
                validate_wav(raw)

    def test_temp_cleanup_and_review(self):
        paths=[]
        def fake(path,model,exe):
            paths.append(path)
            self.assertTrue(path.is_file())
            self.assertEqual(model,'test-model')
            return ' Ce ai observat? '
        result=transcribe_turn(wav_bytes(),'test-model',provider=fake)
        self.assertEqual(result['transcript'],'Ce ai observat?')
        self.assertFalse(result['submitted_to_chat'])
        self.assertFalse(paths[0].exists())

    def test_cleanup_on_failure(self):
        paths=[]
        def fake(path,*args):
            paths.append(path)
            raise OSError('injected')
        with self.assertRaises(OSError):
            transcribe_turn(wav_bytes(),'test-model',provider=fake)
        self.assertFalse(paths[0].exists())

    def test_invalid_transcript(self):
        for result in ('','x'*501,'a\x00b',None):
            with self.assertRaises(ValueError):
                transcribe_turn(wav_bytes(),'test-model',provider=lambda *args:result)


@unittest.skipIf(TestClient is None,'Install web dependencies')
class VoiceApiTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.provider=Mock(return_value='Care este energia ta?')
        app=create_app(Path(tmp.name)/'world.sqlite3',speech_model='test-model',speech_provider=self.provider)
        self.client=TestClient(app,base_url='http://127.0.0.1:8765')
        self.client.__enter__()
        self.addCleanup(self.client.__exit__,None,None,None)
        self.headers={'Content-Type':'audio/wav','X-DNA-Token':self.client.get('/api/session').json()['token']}

    def test_local_transcription_no_mutation(self):
        before=self.client.get('/api/state').json()
        self.assertTrue(before['speech_enabled'])
        r=self.client.post('/api/transcribe',content=wav_bytes(),headers=self.headers)
        self.assertEqual(r.status_code,200)
        self.assertFalse(r.json()['submitted_to_chat'])
        self.assertEqual(r.json()['transcript'],'Care este energia ta?')
        self.assertEqual(before,self.client.get('/api/state').json())
        self.provider.assert_called_once()
        self.assertFalse(self.provider.call_args.args[0].exists())

    def test_guards(self):
        raw=wav_bytes()
        for headers,status in (({'Content-Type':'audio/wav'},403),
                               ({**self.headers,'Origin':'http://evil.test'},403),
                               ({**self.headers,'Content-Type':'application/json'},415)):
            self.assertEqual(self.client.post('/api/transcribe',content=raw,headers=headers).status_code,status)
        self.assertEqual(self.client.post('/api/transcribe',content=b'x'*(MAX_WAV_BYTES+1),headers=self.headers).status_code,413)
        self.assertEqual(self.client.post('/api/transcribe',content=b'invalid',headers=self.headers).status_code,422)
        self.provider.assert_not_called()

    def test_service_disabled(self):
        with tempfile.TemporaryDirectory() as d:
            with TestClient(create_app(Path(d)/'world.sqlite3'),base_url='http://127.0.0.1:8765') as c:
                self.assertFalse(c.get('/api/state').json()['speech_enabled'])
                h={**self.headers,'X-DNA-Token':c.get('/api/session').json()['token']}
                self.assertEqual(c.post('/api/transcribe',content=wav_bytes(),headers=h).status_code,503)

    def test_provider_failure(self):
        self.provider.side_effect=OSError('local failure')
        self.assertEqual(self.client.post('/api/transcribe',content=wav_bytes(),headers=self.headers).status_code,503)
