'use strict';
(function(){
  let phase='idle',epoch=0,stream=null,context=null,node=null,timer=null,request=null,enabled=false;
  const active=()=>phase!=='idle';
  function refresh(){
    byId('voiceStart').disabled=!enabled||!connected||busy||capturing||active()||document.hidden||Boolean(window.DNAMultimodal?.active());
    byId('voiceFinish').disabled=phase!=='recording';
    byId('voiceCancel').disabled=!active();
  }
  function release(){
    if(timer!==null){clearTimeout(timer);timer=null;}
    if(stream){const s=stream;stream=null;s.getTracks().forEach(t=>t.stop());}
    if(node){node.port.onmessage=null;node.disconnect();node=null;}
    if(context){const c=context;context=null;c.close().catch(()=>{});}
  }
  function cancel(reason='Recording cancelled'){
    epoch++;release();
    if(request){request.abort();request=null;}
    phase='idle';text('voiceStatus',reason);controls();
  }
  async function receive(data,g){
    if(g!==epoch||!['recording','finishing'].includes(phase))return;
    release();phase='transcribing';controls();
    text('voiceStatus','Transcribing locally…');
    try{
      const wav=window.DNAVoiceWav.encode(data.samples,data.rate);
      const c=new AbortController();request=c;
      const response=await fetch('/api/transcribe',{method:'POST',headers:{'Content-Type':'audio/wav','X-DNA-Token':token},body:wav,signal:c.signal});
      if(g!==epoch)return;
      const result=await response.json();
      if(g!==epoch)return;
      if(!response.ok)throw Error(typeof result.detail==='string'?result.detail:'Transcription failed');
      byId('chatQuestion').value=result.transcript;
      text('voiceStatus','Transcript ready ('+result.duration.toFixed(1)+' s). Review, then Ask Alpha.');
    }catch(error){if(g===epoch)text('voiceStatus',error.message);}
    finally{if(g===epoch){request=null;phase='idle';controls();}}
  }
  byId('voiceStart').onclick=async()=>{
    if(active()||!enabled||!connected||document.hidden||capturing||window.DNAMultimodal?.active())return;
    const g=++epoch;phase='permission';text('voiceStatus','Requesting microphone…');controls();
    window.speechSynthesis?.cancel();
    let acquired=null;
    try{
      if(!navigator.mediaDevices?.getUserMedia||!window.AudioContext||!window.AudioWorkletNode)throw Error('Browser audio capture unavailable');
      acquired=await navigator.mediaDevices.getUserMedia({video:false,audio:{channelCount:1,echoCancellation:true}});
      if(g!==epoch){acquired.getTracks().forEach(t=>t.stop());return;}
      if(document.hidden||!connected){acquired.getTracks().forEach(t=>t.stop());cancel();return;}
      stream=acquired;
      for(const t of stream.getTracks())t.addEventListener('ended',()=>{if(g===epoch)cancel('Microphone disconnected');});
      context=new AudioContext();
      await context.audioWorklet.addModule('/static/voice_worklet.js');
      if(g!==epoch)return;
      await context.resume();
      if(g!==epoch)return;
      node=new AudioWorkletNode(context,'dna-recorder',{numberOfInputs:1,numberOfOutputs:1,outputChannelCount:[1]});
      node.port.onmessage=e=>receive(e.data,g);
      node.onprocessorerror=()=>{if(g===epoch)cancel('Audio processor failed');};
      context.createMediaStreamSource(stream).connect(node);
      const silence=context.createGain();silence.gain.value=0;node.connect(silence).connect(context.destination);
      phase='recording';text('voiceStatus','RECORDING · maximum 12 seconds');controls();
      timer=setTimeout(()=>{if(g===epoch)finish();},12000);
    }catch(error){if(acquired&&acquired!==stream)acquired.getTracks().forEach(t=>t.stop());if(g===epoch)cancel(error.message);}
  };
  function finish(){
    if(phase!=='recording'||!node)return;
    if(timer!==null)clearTimeout(timer);
    phase='finishing';text('voiceStatus','Finishing recording…');controls();
    node.port.postMessage('finish');
    const g=epoch;
    timer=setTimeout(()=>{if(g===epoch&&phase==='finishing')cancel('Audio processor did not finish');},1500);
  }
  byId('voiceFinish').onclick=finish;
  byId('voiceCancel').onclick=()=>cancel();
  document.addEventListener('visibilitychange',()=>{if(document.hidden&&active())cancel('Cancelled: tab hidden');else refresh();});
  window.addEventListener('pagehide',()=>{if(active())cancel();});
  function render(s){
    const was=enabled;enabled=Boolean(s.speech_enabled);
    if(was&&!enabled&&active())cancel('Speech service disabled');
    text('voiceAvailability',enabled?'Local Whisper configured':'Speech model not configured. See setup guide.');
    refresh();
  }
  window.DNAVoice={active,controls:refresh,render,cancel};
  refresh();
})();
