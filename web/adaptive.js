'use strict';
(function(){
  let current=null;
  function refresh(){byId('adaptiveToggle').disabled=!connected||busy||!current;}
  byId('adaptiveToggle').onclick=()=>{if(current)post('/api/adaptive',{enabled:!current.enabled});};
  function render(s){
    const a=s.adaptive;if(!a)return;current=a;
    text('adaptiveToggle',a.enabled?'Disable adaptive policy':'Enable adaptive policy');
    text('adaptiveStatus',(a.enabled&&s.environment.enabled?'Adaptive virtual policy active':a.enabled?'Adaptive selected · enable initiative to apply':'Shadow learning only')+' · '+a.samples+' predictions · '+a.contexts+' contexts');
    const scores=byId('adaptiveScores');scores.replaceChildren();
    for(const [name,value] of Object.entries(a.brier)){
      const p=document.createElement('p');p.textContent=name+' · '+(value===null?'—':value.toFixed(4));scores.append(p);
    }
    const last=a.last_prediction,weights=byId('adaptiveWeights');weights.replaceChildren();
    text('adaptiveLatest',last.action?'Tick '+last.step+' · '+last.action+' · prediction '+pct(last.estimate)+' · reward '+last.reward:'No rewarded action in latest tick');
    if(last.weights)for(const [name,value] of Object.entries(last.weights))meter(weights,name,value);
    const plan=a.last_plan;
    text('adaptivePlan',plan.goal?'Target '+plan.target.join(', ')+' · proposed '+plan.next+' · chosen '+plan.chosen:'No adaptive target');
    text('consolidationStatus',a.ticks+' ticks since upgrade · '+a.pending_window_ticks+'/64 in current window · '+a.summaries.length+'/16 retained');
    const root=byId('consolidationRows');root.replaceChildren();
    for(const w of a.summaries.slice(-5).reverse()){
      const p=document.createElement('p');
      p.textContent='Ticks '+w.start+'–'+w.end+' · reward/tick '+w.reward_per_tick.toFixed(3)+' · energy '+pct(w.mean_energy)+' · blocked '+w.blocked+' · Brier '+(w.ensemble_brier===null?'—':w.ensemble_brier.toFixed(4));
      root.append(p);
    }
    refresh();
  }
  window.DNAAdaptive={controls:refresh,render};
  refresh();
})();
