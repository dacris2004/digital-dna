'use strict';
(function(){
  const start=document.getElementById('cameraStart'),stopButton=document.getElementById('cameraStop');
  const video=document.getElementById('cameraPreview'),status=document.getElementById('cameraStatus');
  const canvas=document.createElement('canvas');canvas.width=64;canvas.height=48;
  const ctx=canvas.getContext('2d',{willReadFrequently:true});
  let stream=null,timer=null,previous=null,epoch=0,starting=false,request=null;
  function active(){return starting||stream!==null;}
  function refresh(online=connected,locked=busy,sampling=capturing){
    start.disabled=!online||locked||sampling||active()||document.hidden;
    stopButton.disabled=!active();
  }
  function stop(reason='CAMERA OFF'){
    epoch++;starting=false;
    if(timer!==null){clearTimeout(timer);timer=null;}
    if(request){request.abort();request=null;}
    if(stream){const tracks=stream.getTracks();stream=null;for(const t of tracks)t.stop();}
    previous=null;video.pause();video.srcObject=null;video.hidden=true;
    status.textContent=reason;refresh();controls();
  }
  async function sample(generation){
    if(generation!==epoch||!stream)return;
    if(document.hidden||!connected){stop();return;}
    try{
      if(video.readyState>=2){
        ctx.drawImage(video,0,0,canvas.width,canvas.height);
        const data=ctx.getImageData(0,0,canvas.width,canvas.height).data;
        const result=window.DNAVisual.extract(data,canvas.width,canvas.height,previous);
        previous=result.gray;
        const controller=new AbortController();request=controller;
        const response=await fetch('/api/vision',{method:'POST',headers:{'Content-Type':'application/json','X-DNA-Token':token},
          body:JSON.stringify(result.features),signal:controller.signal});
        if(generation!==epoch)return;
        request=null;
        if(!response.ok)throw Error('Vision API '+response.status);
        const value=await response.json();
        if(generation!==epoch)return;
        status.textContent='CAMERA ON · '+value.cue+' · sample '+value.samples;
      }
    }catch(error){if(generation===epoch)stop('CAMERA OFF · '+error.message);return;}
    if(generation===epoch)timer=setTimeout(()=>sample(generation),500);
  }
  start.onclick=async()=>{
    if(active()||!connected||document.hidden||capturing)return;
    starting=true;const generation=++epoch;status.textContent='REQUESTING CAMERA PERMISSION';controls();
    let acquired=null;
    try{
      if(!navigator.mediaDevices?.getUserMedia)throw Error('Camera unavailable on this origin');
      acquired=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480}},audio:false});
      if(generation!==epoch||document.hidden||!connected){acquired.getTracks().forEach(t=>t.stop());if(generation===epoch)stop();return;}
      stream=acquired;starting=false;
      for(const track of stream.getTracks())track.addEventListener('ended',()=>{if(generation===epoch)stop('CAMERA OFF · device ended');});
      video.srcObject=stream;video.hidden=false;await video.play();
      if(generation!==epoch)return;
      status.textContent='CAMERA ON';controls();sample(generation);
    }catch(error){if(acquired&&acquired!==stream)acquired.getTracks().forEach(t=>t.stop());if(generation===epoch)stop('CAMERA OFF · '+error.message);}
  };
  stopButton.onclick=()=>stop();
  document.addEventListener('visibilitychange',()=>{if(document.hidden&&active())stop('CAMERA OFF · tab hidden');else refresh();});
  window.addEventListener('pagehide',()=>{if(active())stop();});
  window.DNACamera={active,stop,controls:refresh};
  controls();
})();
