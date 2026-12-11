'use strict';
(function(){
  let stream=null,ctx=null,analyser=null,timer=null,request=null,generation=0,starting=false;
  let latest=null;
  const active=()=>starting||stream!==null;
  const localStatus=s=>text('audioStatus',s);
  function refresh(){
    byId('audioStart').disabled=!connected||busy||capturing||active()||document.hidden||Boolean(window.DNAVoice?.active());
    byId('audioStop').disabled=!active();
    byId('goalsToggle').disabled=!connected||busy||!latest;
    const canRate=connected&&!busy&&latest&&!running&&latest.step>latest.feedback.last_step&&latest.step>0;
    byId('positive').disabled=!canRate;byId('negative').disabled=!canRate;
    byId('recallButton').disabled=!connected;
    byId('speak').disabled=!connected;
  }
  async function notifyStop(){
    if(!connected)return;
    try{await fetch('/api/audio',{method:'POST',headers:{'Content-Type':'application/json','X-DNA-Token':token},body:'{"stop":true}'});}catch(e){}
  }
  function stop(reason='MICROPHONE OFF'){
    const wasActive=active();
    generation++;starting=false;
    if(timer!==null){clearTimeout(timer);timer=null;}
    if(request){request.abort();request=null;}
    if(stream){const old=stream;stream=null;old.getTracks().forEach(t=>t.stop());}
    if(ctx){const old=ctx;ctx=null;old.close().catch(()=>{});}
    analyser=null;localStatus(reason);controls();
    if(wasActive)void notifyStop();
  }
  async function sample(g){
    if(g!==generation||!stream)return;
    if(!connected||document.hidden){stop();return;}
    try{
      const data=new Float32Array(analyser.fftSize);analyser.getFloatTimeDomainData(data);
      let energy=0,peak=0,crossings=0;
      for(let i=0;i<data.length;i++){const x=Math.max(-1,Math.min(1,data[i]));energy+=x*x;peak=Math.max(peak,Math.abs(x));if(i&&(x<0)!==(data[i-1]<0))crossings++;}
      const features={rms:Math.min(peak,Math.sqrt(energy/data.length)),peak,zero_crossings:crossings/(data.length-1)};
      const c=new AbortController();request=c;
      const response=await fetch('/api/audio',{method:'POST',headers:{'Content-Type':'application/json','X-DNA-Token':token},body:JSON.stringify(features),signal:c.signal});
      if(g!==generation)return;
      request=null;
      if(!response.ok)throw Error('Audio API '+response.status);
      const result=await response.json();if(g!==generation)return;
      localStatus('MICROPHONE ON · sample '+result.samples);
    }catch(error){if(g===generation)stop('MICROPHONE OFF · '+error.message);return;}
    if(g===generation)timer=setTimeout(()=>sample(g),500);
  }
  byId('audioStart').onclick=async()=>{
    if(active()||!connected||capturing||document.hidden||window.DNAVoice?.active())return;
    const g=++generation;starting=true;localStatus('REQUESTING MICROPHONE PERMISSION');controls();
    let acquired=null;
    try{
      if(!navigator.mediaDevices?.getUserMedia)throw Error('Microphone unavailable');
      acquired=await navigator.mediaDevices.getUserMedia({video:false,audio:true});
      if(g!==generation||!connected||document.hidden){acquired.getTracks().forEach(t=>t.stop());if(g===generation)stop();return;}
      stream=acquired;starting=false;
      for(const track of stream.getTracks())track.addEventListener('ended',()=>{if(g===generation)stop('MICROPHONE OFF · device ended');});
      ctx=new AudioContext();await ctx.resume();
      if(g!==generation)return;
      analyser=ctx.createAnalyser();analyser.fftSize=2048;ctx.createMediaStreamSource(stream).connect(analyser);
      localStatus('MICROPHONE ON');controls();sample(g);
    }catch(error){if(acquired&&acquired!==stream)acquired.getTracks().forEach(t=>t.stop());if(g===generation)stop('MICROPHONE OFF · '+error.message);}
  };
  byId('audioStop').onclick=()=>stop();
  byId('goalsToggle').onclick=()=>{if(latest)post('/api/goals',{enabled:!latest.goal.enabled});};
  for(const [id,value] of [['positive',1],['negative',-1]])byId(id).onclick=()=>{if(latest)post('/api/feedback',{step:latest.step,value});};
  byId('recallButton').onclick=async()=>{
    try{const q=byId('recallCue').value;const res=await fetch('/api/recall?limit=10'+(q?'&cue='+encodeURIComponent(q):''));if(!res.ok)throw Error('Recall failed');const data=await res.json();const panel=byId('recallResults');panel.replaceChildren();for(const e of data.episodes){const p=document.createElement('p');p.textContent='Tick '+e.step+' · '+(e.cue||'—')+' → '+e.action+' · '+e.goal;panel.append(p);}if(!data.episodes.length)panel.textContent='No matching episodes.';}catch(e){text('message',e.message);}
  };
  byId('speak').onclick=async()=>{
    try{const res=await fetch('/api/report');if(!res.ok)throw Error('Report unavailable');const data=await res.json();text('voiceReport',data.text);
      if(!window.speechSynthesis)throw Error('Speech synthesis unavailable; read the report above.');
      const voices=speechSynthesis.getVoices().filter(v=>v.localService&&v.lang.toLowerCase().startsWith('ro'));
      if(!voices.length)throw Error('No installed Romanian local voice; enable one in macOS settings.');
      speechSynthesis.cancel();const u=new SpeechSynthesisUtterance(data.text);u.voice=voices[0];u.lang=voices[0].lang;speechSynthesis.speak(u);
    }catch(e){text('message',e.message);}
  };
  byId('stopSpeech').onclick=()=>window.speechSynthesis?.cancel();
  function render(s){
    if(!s.audio||!s.feedback||!s.goal)return;
    latest=s;
    const meters=byId('audioMeters');meters.replaceChildren();
    for(const [name,value] of Object.entries(s.audio.latest))meter(meters,name,value);
    text('audioStats','Samples '+s.audio.samples+' · server status '+s.audio.status);
    text('goalsToggle',s.goal.enabled?'Disable goals':'Enable goals');
    text('goalStatus','Selected simulated goal: '+s.goal.selected);
    const gm=byId('goalMeters');gm.replaceChildren();for(const [n,v] of Object.entries(s.goal.scores))meter(gm,n,v);
    text('feedbackStats','Feedback events '+s.feedback.total+' · last rated tick '+s.feedback.last_step);
    text('episodeStats','New episodes since upgrade: '+s.episodes.total+' · recent memory retains 64.');
    refresh();
  }
  document.addEventListener('visibilitychange',()=>{if(document.hidden&&active())stop('MICROPHONE OFF · tab hidden');else refresh();});
  window.addEventListener('pagehide',()=>{if(active())stop();window.speechSynthesis?.cancel();});
  window.DNAMultimodal={active,stop,controls:refresh,render};
  refresh();
})();
