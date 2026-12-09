'use strict';
(function(root){
  function extract(rgba,w,h,previous=null){
    if(!Number.isInteger(w)||!Number.isInteger(h)||w<1||h<1||rgba.length!==w*h*4)
      throw Error('Invalid frame dimensions');
    const n=w*h, gray=new Float32Array(n);
    let red=0,green=0,blue=0,sum=0,sq=0,changed=0,edges=0,pairs=0;
    for(let i=0;i<n;i++){
      const r=rgba[i*4]/255,g=rgba[i*4+1]/255,b=rgba[i*4+2]/255;
      const v=Math.fround(.299*r+.587*g+.114*b);
      gray[i]=v;red+=r;green+=g;blue+=b;sum+=v;sq+=v*v;
      if(previous&&previous.length===n)changed+=Math.abs(v-previous[i]);
      if(i%w){edges+=Math.abs(v-gray[i-1]);pairs++;}
      if(i>=w){edges+=Math.abs(v-gray[i-w]);pairs++;}
    }
    const brightness=Math.min(1,Math.max(0,sum/n));
    const clamp=v=>Math.min(1,Math.max(0,v));
    return {gray,features:{brightness,contrast:clamp(Math.sqrt(Math.max(0,sq/n-brightness*brightness))),
      motion:clamp(changed/n),red:clamp(red/n),green:clamp(green/n),blue:clamp(blue/n),
      edges:clamp(edges/Math.max(1,pairs))}};
  }
  if(typeof module!=='undefined'&&module.exports)module.exports={extract};
  else root.DNAVisual={extract};
})(typeof window!=='undefined'?window:globalThis);
