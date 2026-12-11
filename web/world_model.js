'use strict';
(function(){
  let current=null;
  function refresh(){byId('initiativeToggle').disabled=!connected||busy||!current;}
  byId('initiativeToggle').onclick=()=>{if(current)post('/api/initiative',{enabled:!current.enabled});};
  function render(s){
    const e=s.environment;if(!e)return;current=e;
    text('initiativeToggle',e.enabled?'Disable initiative':'Enable initiative');
    text('objectStatus','Object stream: '+e.object_status+' · samples '+e.object_samples+' · current '+(e.current_labels.join(', ')||'—'));
    const root=byId('objectLabels');root.replaceChildren();
    for(const [name,n] of Object.entries(e.object_counts)){const p=document.createElement('p');p.textContent=name+' · '+n+' observations';root.append(p);}
    text('fusionStatus','Learned contexts '+e.contexts_learned+' · latest '+(e.last_context?.key||'—'));
    const mae=x=>x==null?'—':x.toFixed(3);
    text('predictionStatus','Pre-update prediction error · context '+mae(e.context_mae)+' · baseline '+mae(e.baseline_mae)+' · n='+e.predictions);
    const p=e.last_plan;
    text('initiativeStatus',e.enabled?(p.goal?p.goal+' · target '+(p.target?.join(', ')||'—')+' · suggested '+p.next+' · chosen '+p.chosen:'Waiting for next tick'):'Initiative disabled');
    const grid=byId('coverage');grid.replaceChildren();
    for(let y=0;y<11;y++)for(let x=0;x<11;x++){
      const n=e.cells[x+','+y]||0,c=document.createElement('div');
      c.className='cell'+(n?' visited':'')+(x===s.pose.x&&y===s.pose.y?' robot':'');
      c.title=x+','+y+' · '+n+' visits';c.setAttribute('aria-label',c.title);grid.append(c);
    }
    text('coverageStatus','Visited virtual cells '+Object.keys(e.cells).length+' / 121');refresh();
  }
  window.DNAWorldModel={controls:refresh,render};
  refresh();
})();
