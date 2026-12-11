'use strict';
(function(root){
  function encode(samples,rate){
    if(!(samples instanceof Float32Array)||!Number.isInteger(rate)||rate<16000||rate>192000||samples.length>rate*12||samples.length<rate*.25)
      throw Error('Invalid recording length or sample rate');
    const count=Math.floor(samples.length*16000/rate);
    const buffer=new ArrayBuffer(44+count*2),view=new DataView(buffer);
    const tag=(at,s)=>{for(let i=0;i<s.length;i++)view.setUint8(at+i,s.charCodeAt(i));};
    tag(0,'RIFF');view.setUint32(4,36+count*2,true);tag(8,'WAVE');tag(12,'fmt ');
    view.setUint32(16,16,true);view.setUint16(20,1,true);view.setUint16(22,1,true);
    view.setUint32(24,16000,true);view.setUint32(28,32000,true);
    view.setUint16(32,2,true);view.setUint16(34,16,true);tag(36,'data');view.setUint32(40,count*2,true);
    // Average each source interval before reducing the sample rate.
    const ratio=rate/16000;
    for(let i=0;i<count;i++){
      const lo=i*ratio,hi=(i+1)*ratio;let sum=0;
      for(let j=Math.floor(lo);j<Math.ceil(hi)&&j<samples.length;j++){
        const weight=Math.max(0,Math.min(hi,j+1)-Math.max(lo,j));
        if(!Number.isFinite(samples[j]))throw Error('Invalid audio sample');
        sum+=samples[j]*weight;
      }
      const x=Math.max(-1,Math.min(1,sum/ratio));
      view.setInt16(44+2*i,Math.round(x<0?x*32768:x*32767),true);
    }
    return buffer;
  }
  if(typeof module!=='undefined'&&module.exports)module.exports={encode};
  else root.DNAVoiceWav={encode};
})(typeof window!=='undefined'?window:globalThis);
