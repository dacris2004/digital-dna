'use strict';
const byId=id=>document.getElementById(id);
let token='', connected=false, running=false, busy=false, capturing=false, socket=null;
let retry=null;
const buttons=['start','pause','step','batch','advise','cueA','cueB','cueC','cueD','capture'];
const pct=n=>(100*n).toFixed(1)+'%';
function text(id,s){byId(id).textContent=s;}
function controls(){
  for(const id of buttons) byId(id).disabled=!connected||busy||(id==='capture'&&capturing);
  if(window.DNACamera)window.DNACamera.controls(connected,busy,capturing);
  if(window.DNAMultimodal)window.DNAMultimodal.controls();
  if(window.DNACognition)window.DNACognition.controls();
  if(window.DNAVoice)window.DNAVoice.controls();
  if(window.DNAWorldModel)window.DNAWorldModel.controls();
  if(window.DNAAdaptive)window.DNAAdaptive.controls();
  if(window.DNAMeta)window.DNAMeta.controls();
  byId('capture').disabled ||= Boolean(window.DNAVoice?.active());
  byId('capture').disabled ||= Boolean(window.DNAMultimodal?.active());
  byId('capture').disabled ||= Boolean(window.DNACamera?.active());
  byId('start').disabled ||= running;
  for(const id of ['pause']) byId(id).disabled ||= !running;
  for(const id of ['step','batch']) byId(id).disabled ||= running;
}
function meter(parent,name,value){
  const row=document.createElement('div');row.className='meter';
  const label=document.createElement('span');label.textContent=name;
  const bar=document.createElement('progress');bar.max=1;bar.value=value;bar.setAttribute('aria-label',name);
  const number=document.createElement('span');number.textContent=pct(value);
  row.append(label,bar,number);parent.append(row);
}
function render(s){
  running=s.running; text('status',running?'RUNNING':'PAUSED');text('cycle','Tick '+s.step);
  const m=byId('meters');m.replaceChildren();for(const [n,v] of [['Energy',s.energy],['Dopamine',s.dopamine],['Stress',s.stress]])meter(m,n,v);
  const q=byId('stimuli');q.replaceChildren();for(const [i,n] of [...'ABCD'].entries())meter(q,n+' / Q',s.q[i]);
  text('cue','Pending cue: '+(s.pending_cue||'—'));
  const arena=byId('arena');arena.replaceChildren();
  for(let y=0;y<11;y++)for(let x=0;x<11;x++){const c=document.createElement('div');c.className='cell'+(x===s.pose.x&&y===s.pose.y?' robot':'');arena.append(c);}
  text('pose','Position: '+s.pose.x+', '+s.pose.y+(s.pose.blocked?' · boundary blocked':''));
  const peers=byId('peers');peers.replaceChildren();
  for(const [name,p] of Object.entries(s.society.peers)){const node=document.createElement('p');node.textContent=name+' · energy '+pct(p.energy)+' · preferred '+(p.preferred||'—');peers.append(node);}
  const rows=byId('events');rows.replaceChildren();
  for(const e of s.events){const tr=document.createElement('tr');for(const v of [e.step,e.cue||'—',e.action,e.reward??'—',pct(e.energy),e.social.a+' / '+e.social.b+(e.social.mutual?' accepted':' declined')]){const td=document.createElement('td');td.textContent=v;tr.append(td);}rows.append(tr);}
  if(s.vision){
    const m=byId('visionMeters');m.replaceChildren();
    const last=s.vision.latest;
    if(last.features)for(const [name,value] of Object.entries(last.features))meter(m,name,value);
    text('visionLatest','Samples '+s.vision.total+' · latest '+(last.cue||'—'));
    const mem=byId('visionMemory');mem.replaceChildren();
    for(const [bin,label] of Object.entries(s.vision.labels)){const b=s.vision.bins[bin];const p=document.createElement('p');p.textContent=bin+' / '+label+' · samples '+(b?.samples||0)+' · consumed '+(b?.consumed||0)+' · matching actions '+(b?.matches||0);mem.append(p);}
  }
  if(s.presence){
    const p=s.presence;
    text('presenceStatus',{'unknown':'UNKNOWN / NO CURRENT SAMPLE','face_detected':'FACE DETECTED','no_face_detected':'NO FACE DETECTED'}[p.status]||'UNKNOWN');
    text('presenceStats','Observed positive intervals: '+p.present_seconds.toFixed(1)+' s · detections '+p.appearances+' · losses '+p.disappearances+' · samples '+p.samples);
    text('presenceAttention','Pending simulated novelty attention: '+pct(p.attention));
    const list=byId('presenceEvents');list.replaceChildren();
    for(const e of p.events.slice(-5).reverse()){const row=document.createElement('p');row.textContent='Sample '+e.sample+' · '+e.event;list.append(row);}
  }
  if(window.DNAMultimodal)window.DNAMultimodal.render(s);
  if(window.DNACognition)window.DNACognition.render(s);
  if(window.DNAVoice)window.DNAVoice.render(s);
  if(window.DNAWorldModel)window.DNAWorldModel.render(s);
  if(window.DNAAdaptive)window.DNAAdaptive.render(s);
  if(window.DNAMeta)window.DNAMeta.render(s);
  if(s.error)text('message',s.error);
  controls();
}
async function post(path,body){
  if(!connected||busy)return;
  busy=true;controls();
  try{const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-DNA-Token':token},body:JSON.stringify(body)});
  if(!response.ok)throw Error('Request rejected ('+response.status+')');
  const data=await response.json();if('running' in data)render(data);return data;
  }catch(e){text('message',e.message);}finally{busy=false;controls();}
}
async function connect(){
  try{
    token=(await (await fetch('/api/session')).json()).token;
    socket=new WebSocket('ws://'+location.host+'/ws');
    socket.onopen=()=>{connected=true;controls();};
    socket.onmessage=e=>render(JSON.parse(e.data));
    socket.onclose=()=>{connected=false;if(window.DNAVoice?.active())window.DNAVoice.cancel('Disconnected');if(window.DNAMultimodal)window.DNAMultimodal.stop();if(window.DNACamera)window.DNACamera.stop();controls();text('status','DISCONNECTED');retry=setTimeout(connect,1500);};
    socket.onerror=()=>socket.close();
  }catch(e){connected=false;controls();retry=setTimeout(connect,1500);}
}
byId('start').onclick=()=>post('/api/control',{running:true});
byId('pause').onclick=()=>post('/api/control',{running:false});
byId('step').onclick=()=>post('/api/step',{steps:1});
byId('batch').onclick=()=>post('/api/step',{steps:100});
byId('advise').onclick=async()=>{const r=await post('/api/advise',{});if(r)text('advisor','Suggested '+r.action+' · '+r.source+' · not executed · tick '+r.step);};
for(const [i,n] of [...'ABCD'].entries())byId('cue'+n).onclick=()=>post('/api/observe',{brightness:i>=2?.8:.2,contrast:0,rms:i%2?.5:.1,zero_crossings:0});
byId('capture').onclick=async()=>{
  if(capturing||window.DNACamera?.active()||window.DNAMultimodal?.active()||window.DNAVoice?.active())return;
  capturing=true;controls();
  let stream=null,ctx=null,video=null;
  try{
    if(!navigator.mediaDevices?.getUserMedia)throw Error('Camera and microphone unavailable');
    stream=await navigator.mediaDevices.getUserMedia({video:true,audio:true});
    video=document.createElement('video');video.muted=true;video.playsInline=true;video.srcObject=stream;await video.play();
    ctx=new AudioContext();await ctx.resume();
    const analyser=ctx.createAnalyser();analyser.fftSize=2048;ctx.createMediaStreamSource(stream).connect(analyser);
    await new Promise(resolve=>setTimeout(resolve,300));
    const canvas=document.createElement('canvas');canvas.width=32;canvas.height=32;const c=canvas.getContext('2d');c.drawImage(video,0,0,32,32);
    const pixels=c.getImageData(0,0,32,32).data;let sum=0,sq=0;
    for(let i=0;i<pixels.length;i+=4){const x=(pixels[i]+pixels[i+1]+pixels[i+2])/765;sum+=x;sq+=x*x;}
    const n=pixels.length/4, brightness=sum/n, contrast=Math.sqrt(Math.max(0,sq/n-brightness*brightness));
    const a=new Float32Array(analyser.fftSize);analyser.getFloatTimeDomainData(a);let energy=0,zc=0;
    for(let i=0;i<a.length;i++){energy+=a[i]*a[i];if(i&&(a[i]<0)!==(a[i-1]<0))zc++;}
    const features={brightness,contrast,rms:Math.min(1,Math.sqrt(energy/a.length)),zero_crossings:zc/(a.length-1)};
    const r=await post('/api/observe',features);if(r)text('message','Local sample mapped to '+r.cue+'. No raw media uploaded.');
  }catch(e){text('message','Capture failed: '+e.message);}
  finally{if(video){video.pause();video.srcObject=null;}if(stream)stream.getTracks().forEach(t=>t.stop());if(ctx)await ctx.close().catch(()=>{});capturing=false;controls();}
};
window.addEventListener('pagehide',()=>{clearTimeout(retry);if(socket){socket.onclose=null;socket.close();}});
controls();connect();
