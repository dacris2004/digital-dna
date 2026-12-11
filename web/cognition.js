'use strict';
(function(){
  let answer='',pending=false,planning=false;
  function refresh(){
    byId('chatSend').disabled=!connected||pending;
    byId('planButton').disabled=!connected||planning;
    byId('chatSpeak').disabled=!answer;
    byId('chatClear').disabled=!connected||pending;
  }
  async function send(path,body){
    const res=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-DNA-Token':token},body:JSON.stringify(body)});
    if(!res.ok)throw Error('Request rejected ('+res.status+')');
    return res.json();
  }
  byId('chatSend').onclick=async()=>{
    if(pending||!connected)return;
    const question=byId('chatQuestion').value.trim();if(!question)return;
    pending=true;refresh();answer='';text('chatAnswer','Processing…');text('chatSource','');
    try{const res=await send('/api/chat',{question,remember:byId('chatRemember').checked});answer=res.text;text('chatAnswer',answer);text('chatSource',res.source+' · snapshot tick '+res.step+(res.source==='llm'?' · unverified model output':''));if(byId('chatAutoSpeak').checked&&!document.hidden&&!window.DNAVoice?.active())byId('chatSpeak').onclick();}
    catch(e){text('chatAnswer',e.message);}finally{pending=false;refresh();}
  };
  byId('chatSpeak').onclick=()=>{
    if(!answer||window.DNAVoice?.active())return;
    if(!window.speechSynthesis){text('chatSource','Speech synthesis unavailable');return;}
    const v=speechSynthesis.getVoices().find(v=>v.localService&&v.lang.toLowerCase().startsWith('ro'));
    if(!v){text('chatSource','No installed local Romanian voice');return;}
    speechSynthesis.cancel();const u=new SpeechSynthesisUtterance(answer);u.voice=v;u.lang=v.lang;speechSynthesis.speak(u);
  };
  byId('chatClear').onclick=async()=>{
    if(pending||!connected)return;
    pending=true;refresh();
    try{await send('/api/conversation/clear',{});answer='';byId('chatQuestion').value='';text('chatAnswer','');text('chatSource','');text('chatMemoryStatus','Memory cleared');window.speechSynthesis?.cancel();}
    catch(e){text('chatMemoryStatus',e.message);}finally{pending=false;refresh();}
  };
  byId('chatStopSpeech').onclick=()=>window.speechSynthesis?.cancel();
  byId('planButton').onclick=async()=>{
    if(planning||!connected)return;
    if(!byId('planX').checkValidity()||!byId('planY').checkValidity()||!byId('planX').value||!byId('planY').value){text('planResult','Enter coordinates from 0 to 10.');return;}
    planning=true;refresh();
    try{const r=await send('/api/plan',{x:Number(byId('planX').value),y:Number(byId('planY').value)});
      text('planResult','Snapshot tick '+r.step+' · '+(r.found?r.steps.length+' steps: '+(r.steps.map(s=>s.action).join(' → ')||'already at target')+' · estimated remaining energy '+pct(r.remaining_energy):'No feasible path within horizon')+' · not executed');
    }catch(e){text('planResult',e.message);}finally{planning=false;refresh();}
  };
  function render(s){
    if(!s.cognition)return;
    text('chatMode',s.llm_enabled?'Optional local LLM configured':'Local rule-based dialogue');
    text('chatMemoryStatus','RAM turns: '+(s.conversation_turns||0)+' / 6');
    const c=s.cognition,root=byId('concepts');root.replaceChildren();
    for(const [name,value] of Object.entries(c.concepts)){const p=document.createElement('p');p.textContent=name+' · '+value.count+' · last tick '+value.last_step;root.append(p);}
    if(!Object.keys(c.concepts).length)root.textContent='No semantic observations consumed yet.';
    const a=c.last_decision,m=byId('auditMeters');m.replaceChildren();
    if(a){text('auditSummary','Tick '+a.step+' · '+a.action+' · '+a.goal+(a.blocked?' · boundary blocked':''));for(const [n,p] of Object.entries(a.policy.probabilities))meter(m,n,p);}
    else text('auditSummary','No audited decisions yet.');
    text('auditError','Audited ticks '+c.total+' · mean absolute reward prediction error '+(c.mean_absolute_prediction_error===null?'—':c.mean_absolute_prediction_error.toFixed(3)));
    refresh();
  }
  window.DNACognition={controls:refresh,render};
  refresh();
})();
