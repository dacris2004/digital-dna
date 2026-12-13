'use strict';
(function(){
  let current=null;
  function refresh(){byId('metaToggle').disabled=!connected||busy||!current;}
  byId('metaToggle').onclick=()=>{if(current)post('/api/metacognition',{enabled:!current.enabled});};
  function line(root,value){const p=document.createElement('p');p.textContent=value;root.append(p);}
  const fmt=x=>x==null?'—':x.toFixed(3);
  function render(s){
    const m=s.metacognition;if(!m)return;current=m;
    const a=m.last_assessment;
    text('metaToggle',m.enabled?'Disable metacognitive policy':'Enable metacognitive policy');
    text('metaStatus',(m.enabled&&s.environment.enabled&&s.adaptive.enabled?'Metacognitive virtual policy active':m.enabled?'Enable initiative and adaptive policy to apply':'Shadow assessment only')+' · '+m.samples+' rewarded observations');
    text('metaErrors','Brier '+fmt(m.brier)+' · calibration error (ECE) '+fmt(m.ece)+' · recent '+fmt(m.short_loss)+' · long '+fmt(m.long_loss));
    text('metaDrift',(m.drift_warning?'Recent error increase — review':'No current error alert')+' · '+m.drift_events+' alert onsets');
    const root=byId('metaAssess');root.replaceChildren();
    for(const [name,v] of Object.entries(a.actions||{})){
      meter(root,name+' uncertainty',v.uncertainty);
      line(root,'Support '+v.effective_support.toFixed(1)+' · prediction '+pct(v.prediction)+' · '+(v.insufficient?'sparse evidence':'support threshold met')+((a.eligible_in_grid||[]).includes(name)?' · feasible move':' · outside feasible move set'));
    }
    text('metaStrategy',a.strategy?'Strategy '+a.strategy+' · suggested '+(a.suggested||'—')+' · actual '+(m.last_outcome.action||'—'):'No current assessment');
    const str=byId('metaStrategies');str.replaceChildren();
    for(const [name,v] of Object.entries(m.strategies)){
      line(str,name+' · '+v.ticks+' ticks · utility '+fmt(v.utility)+' · new cells '+v.new_cells+' · new context/action pairs '+v.new_pairs);
    }
    const cal=byId('metaCalibration');cal.replaceChildren();
    for(const b of m.calibration){
      line(cal,pct(b.lower)+'–'+pct(b.upper)+' · n='+b.n+' · predicted '+(b.predicted===null?'—':pct(b.predicted))+' · observed '+(b.observed===null?'—':pct(b.observed)));
    }
    const prog=byId('metaProgress');prog.replaceChildren();
    for(const w of m.summaries.slice(-5).reverse()){
      line(prog,'Ticks '+w.start+'–'+w.end+' · Brier '+fmt(w.brier)+' · new cells '+w.new_cells+' · new pairs '+w.new_pairs);
    }
    refresh();
  }
  window.DNAMeta={controls:refresh,render};
  refresh();
})();
