"""Local-only Digital DNA dashboard, API and read-only WebSocket."""
import argparse
import asyncio
import json
import secrets
import subprocess
import shutil
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from llm_advisor import local_chat, local_dialogue
from runtime_engine import Runtime
from multimodal import report
from voice_turn import transcribe_turn, MAX_WAV_BYTES
from conversation_memory import ConversationMemory

STATIC=Path(__file__).resolve().parent/'web'
HOSTS=['127.0.0.1','localhost']
CSP="default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self' ws://127.0.0.1:* ws://localhost:*; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"


def create_app(path='world.sqlite3',seed=42,peers=4,model=None,model_port=11434,interval=.5,
               speech_model=None,speech_executable='whisper-cli',speech_provider=None):
    runtime=Runtime(path,seed,peers)
    token=secrets.token_urlsafe(32)
    control={'running':False,'error':None}
    provider=(lambda ctx:local_chat(ctx,model,model_port)) if model else None

    dialog_provider=(lambda question,ctx:local_dialogue(question,ctx,model,model_port)) if model else None
    dialogue_lock=asyncio.Lock()
    conversation=ConversationMemory()
    speech_lock=asyncio.Lock()
    speech_enabled=bool(speech_model and (speech_provider is not None or (Path(speech_model).is_file() and shutil.which(speech_executable))))

    async def loop():
        while True:
            await asyncio.sleep(interval)
            if control['running']:
                try:
                    runtime.advance()
                except Exception:
                    control.update(running=False,error='Runtime error; paused')

    @asynccontextmanager
    async def lifespan(app):
        task=asyncio.create_task(loop())
        try:
            yield
        finally:
            control['running']=False
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app=FastAPI(title='Digital DNA 6.0',version='6.0.0',lifespan=lifespan,
                docs_url=None,redoc_url=None,openapi_url=None)
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=HOSTS)
    app.mount('/static',StaticFiles(directory=STATIC),name='static')

    @app.middleware('http')
    async def protect(request:Request,call_next):
        origin=request.headers.get('origin')
        host=request.headers.get('host','')
        if origin is not None and origin!=f'http://{host}':
            return JSONResponse({'detail':'Cross-origin request rejected'},status_code=403)
        if request.method=='POST':
            size=request.headers.get('content-length')
            limit=MAX_WAV_BYTES if request.url.path=='/api/transcribe' else 4096
            if size is None or not size.isdecimal() or int(size)>limit:
                return JSONResponse({'detail':'Request too large or missing length'},status_code=413)
            supplied=request.headers.get('x-dna-token','')
            if not secrets.compare_digest(supplied.encode(),token.encode()):
                return JSONResponse({'detail':'Invalid local session token'},status_code=403)
        response=await call_next(request)
        response.headers['Cache-Control']='no-store'
        response.headers['Content-Security-Policy']=CSP
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['Referrer-Policy']='no-referrer'
        response.headers['Permissions-Policy']='camera=(self), microphone=(self)'
        return response

    def snapshot():
        return {**runtime.status(),'running':control['running'],'error':control['error'],
                'llm_enabled':provider is not None,'speech_enabled':speech_enabled,'conversation_turns':len(conversation.turns)}

    @app.get('/')
    async def index():
        return FileResponse(STATIC/'index.html')

    @app.get('/api/session')
    async def session():
        return {'token':token}

    @app.get('/api/state')
    async def state():
        return snapshot()

    @app.post('/api/step')
    async def step(body:dict):
        if set(body)!={'steps'} or type(body['steps']) is not int or not 1<=body['steps']<=100:
            raise HTTPException(422,'Steps must be an integer in 1..100')
        if control['running']:
            raise HTTPException(409,'Pause before manual steps')
        runtime.advance(body['steps'])
        return snapshot()

    @app.post('/api/control')
    async def change(body:dict):
        if set(body)!={'running'} or type(body['running']) is not bool:
            raise HTTPException(422,'Expected boolean running')
        control.update(running=body['running'],error=None)
        return snapshot()

    @app.post('/api/observe')
    async def observe(body:dict):
        try:
            return runtime.observe(body)
        except ValueError as exc:
            raise HTTPException(422,str(exc))

    @app.post('/api/vision')
    async def vision(body:dict):
        try:
            return runtime.observe_visual(body)
        except ValueError as exc:
            raise HTTPException(422,str(exc))

    @app.post('/api/presence')
    async def presence(body:dict):
        try:
            return runtime.observe_presence(body)
        except ValueError as exc:
            raise HTTPException(422,str(exc))

    @app.post('/api/audio')
    async def audio(body:dict):
        try:
            return runtime.observe_audio(body)
        except ValueError as exc:
            raise HTTPException(422,str(exc))

    @app.post('/api/scene')
    async def scene(body:dict):
        try:
            return runtime.observe_scene(body)
        except ValueError as exc:
            raise HTTPException(422,str(exc))

    @app.post('/api/objects')
    async def objects(body:dict):
        try:
            return runtime.observe_objects(body)
        except ValueError as exc:
            raise HTTPException(422,str(exc))

    @app.post('/api/metacognition')
    async def metacognition(body:dict):
        if set(body)!={'enabled'}:
            raise HTTPException(422,'Expected enabled')
        try:
            runtime.set_metacognition(body['enabled'])
            return snapshot()
        except ValueError as exc:
            raise HTTPException(422,str(exc))

    @app.post('/api/adaptive')
    async def adaptive(body:dict):
        if set(body)!={'enabled'}:
            raise HTTPException(422,'Expected enabled')
        try:
            runtime.set_adaptive(body['enabled'])
            return snapshot()
        except ValueError as exc:
            raise HTTPException(422,str(exc))

    @app.post('/api/initiative')
    async def initiative(body:dict):
        if set(body)!={'enabled'}:
            raise HTTPException(422,'Expected enabled')
        try:
            runtime.set_initiative(body['enabled'])
            return snapshot()
        except ValueError as exc:
            raise HTTPException(422,str(exc))

    @app.post('/api/goals')
    async def goals(body:dict):
        if set(body)!={'enabled'}:
            raise HTTPException(422,'Expected enabled')
        try:
            runtime.set_goals(body['enabled'])
            return snapshot()
        except ValueError as exc:
            raise HTTPException(422,str(exc))

    @app.post('/api/feedback')
    async def feedback(body:dict):
        if control['running']:
            raise HTTPException(409,'Pause before feedback')
        if set(body)!={'step','value'}:
            raise HTTPException(422,'Expected step and value')
        try:
            runtime.give_feedback(body['step'],body['value'])
            return snapshot()
        except ValueError as exc:
            raise HTTPException(422,str(exc))

    @app.get('/api/recall')
    async def recall(cue:str=None,limit:int=10):
        try:
            return {'episodes':runtime.recall(cue,limit)}
        except ValueError as exc:
            raise HTTPException(422,str(exc))

    @app.get('/api/report')
    async def voice_report():
        return {'text':report(runtime.status(0)),'language':'ro-RO'}

    @app.post('/api/transcribe')
    async def transcribe(request:Request):
        if not speech_enabled:
            raise HTTPException(503,'Configure a local speech model first')
        if request.headers.get('content-type','').split(';',1)[0].strip().lower()!='audio/wav':
            raise HTTPException(415,'Expected audio/wav')
        if speech_lock.locked():
            raise HTTPException(409,'One transcription at a time')
        async with speech_lock:
            data=bytearray()
            async for chunk in request.stream():
                if len(data)+len(chunk)>MAX_WAV_BYTES:
                    raise HTTPException(413,'Recording too large')
                data.extend(chunk)
            try:
                kwargs={'provider':speech_provider} if speech_provider is not None else {}
                return await asyncio.to_thread(transcribe_turn,bytes(data),speech_model,speech_executable,**kwargs)
            except ValueError as exc:
                raise HTTPException(422,str(exc))
            except (OSError,subprocess.SubprocessError):
                raise HTTPException(503,'Local transcription failed')

    @app.post('/api/chat')
    async def chat(body:dict):
        if not {'question'}<=set(body)<= {'question','remember'} or type(body.get('remember',False)) is not bool:
            raise HTTPException(422,'Expected question and optional boolean remember')
        if dialogue_lock.locked():
            raise HTTPException(409,'One dialogue request at a time')
        async with dialogue_lock:
            try:
                remember=body.get('remember',False)
                result=await asyncio.to_thread(runtime.chat,body['question'],dialog_provider,conversation.history() if remember else None)
                if remember:
                    conversation.append(body['question'],result)
                return {**result,'remembered':remember,'conversation_turns':len(conversation.turns)}
            except ValueError as exc:
                raise HTTPException(422,str(exc))

    @app.post('/api/conversation/clear')
    async def clear_conversation(body:dict):
        if body:
            raise HTTPException(422,'Expected empty object')
        if dialogue_lock.locked():
            raise HTTPException(409,'Wait for current dialogue before clearing')
        async with dialogue_lock:
            conversation.clear()
        return {'conversation_turns':0}

    @app.post('/api/plan')
    async def plan(body:dict):
        if not {'x','y'}<=set(body)<= {'x','y','horizon'}:
            raise HTTPException(422,'Expected x, y and optional horizon')
        try:
            return await asyncio.to_thread(runtime.plan,body['x'],body['y'],body.get('horizon',40))
        except ValueError as exc:
            raise HTTPException(422,str(exc))

    @app.post('/api/advise')
    async def advise(body:dict):
        if body:
            raise HTTPException(422,'Expected empty object')
        # Inference does not block the simulation loop; it is read-only.
        return await asyncio.to_thread(runtime.advise,provider)

    @app.websocket('/ws')
    async def websocket(ws:WebSocket):
        host=ws.headers.get('host','')
        if ws.headers.get('origin')!=f'http://{host}':
            await ws.close(code=1008)
            return
        await ws.accept()
        try:
            while True:
                await ws.send_json(snapshot())
                await asyncio.sleep(interval)
        except (WebSocketDisconnect,RuntimeError):
            return

    return app


def main():
    import uvicorn
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',default='world.sqlite3')
    p.add_argument('--port',type=int,default=8765)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--peers',type=int,default=4)
    p.add_argument('--model')
    p.add_argument('--model-port',type=int,default=11434)
    p.add_argument('--speech-model',help='Path to trusted multilingual whisper.cpp model')
    p.add_argument('--speech-executable',default='whisper-cli')
    a=p.parse_args()
    if a.speech_model and (not Path(a.speech_model).is_file() or not shutil.which(a.speech_executable)):
        p.error('Speech model or whisper-cli executable not found')
    if not 1<=a.port<=65535 or not 1<=a.model_port<=65535:
        p.error('Invalid port')
    uvicorn.run(create_app(a.db,a.seed,a.peers,a.model,a.model_port,
                           speech_model=a.speech_model,speech_executable=a.speech_executable),
                host='127.0.0.1',port=a.port)


if __name__=='__main__':
    main()
