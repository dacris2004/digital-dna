'use strict';
class DNARecorder extends AudioWorkletProcessor{
  constructor(){
    super();this.done=false;this.buffer=new Float32Array(Math.floor(sampleRate*12));this.length=0;
    this.port.onmessage=e=>{if(e.data==='finish')this.finish();};
  }
  finish(){
    if(this.done)return;
    this.done=true;
    const samples=this.buffer.slice(0,this.length);
    this.buffer=null;
    this.port.postMessage({samples,rate:sampleRate},[samples.buffer]);
  }
  process(inputs){
    if(this.done)return false;
    const channel=inputs[0]?.[0];
    if(channel){
      const n=Math.min(channel.length,this.buffer.length-this.length);
      this.buffer.set(channel.subarray(0,n),this.length);this.length+=n;
      if(this.length>=this.buffer.length)this.finish();
    }
    // Output stays silent; no microphone monitoring.
    return !this.done;
  }
}
registerProcessor('dna-recorder',DNARecorder);
