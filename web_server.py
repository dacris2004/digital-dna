"""Local-only Digital DNA dashboard, API and read-only WebSocket."""
import argparse
import asyncio
import json
import secrets
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from llm_advisor import local_chat, local_dialogue
from runtime_engine import Runtime
from multimodal import report

STATIC=Path(__file__).resolve().parent/'web'
HOSTS=['127.0.0.1','localhost']
CSP="default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self' ws://127.0.0.1:* ws://localhost:*; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"


def create_app(path='world.sqlite3',seed=42,peers=4,model=None,model_port=11434,interval=.5):
    runtime=Runtime(path,seed,peers)
    token=secrets.token_urlsafe(32)
    control={'running':False,'error':None}
    provider=(lambda ctx:local_chat(ctx,model,model_port)) if model else None

    dialog_provider=(lambda question,ctx:local_dialogue(question,ctx,model,model_port)) if model else None
    dialogue_lock=asyncio.Lock()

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

    app=FastAPI(title='Digital DNA 3.0',version='3.0.0',lifespan=lifespan,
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
            if size is None or not size.isdecimal() or int(size)>4096:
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
                'llm_enabled':provider is not None}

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

    @app.post('/api/chat')
    async def chat(body:dict):
        if set(body)!={'question'}:
            raise HTTPException(422,'Expected question')
        if dialogue_lock.locked():
            raise HTTPException(409,'One dialogue request at a time')
        async with dialogue_lock:
            try:
                return await asyncio.to_thread(runtime.chat,body['question'],dialog_provider)
            except ValueError as exc:
                raise HTTPException(422,str(exc))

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
    a=p.parse_args()
    if not 1<=a.port<=65535 or not 1<=a.model_port<=65535:
        p.error('Invalid port')
    uvicorn.run(create_app(a.db,a.seed,a.peers,a.model,a.model_port),
                host='127.0.0.1',port=a.port)


if __name__=='__main__':
    main()
