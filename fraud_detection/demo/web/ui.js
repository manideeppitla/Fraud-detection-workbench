'use strict';
const $=id=>document.getElementById(id);
const labels={naive_random_baseline:'Random baseline',logistic_regression:'Logistic regression',random_forest:'Random forest',xgboost_no_engineered_features:'XGBoost · raw features',xgboost_final:'XGBoost · engineered + anomaly'};
const statuses={pending:'Pending',confirmed_fraud:'Confirmed fraud',false_alarm:'False alarm'};
let current='review', cases={}, busy=false;
function element(tag,value,cls){const e=document.createElement(tag);if(value!==undefined)e.textContent=String(value);if(cls)e.className=cls;return e;}
const pct=x=>(100*x).toFixed(1)+'%';
const INR_PER_MODEL_UNIT=90;
const money=x=>new Intl.NumberFormat('en-IN',{style:'currency',currency:'INR'}).format(Number(x)*INR_PER_MODEL_UNIT);
function status(text,failure=false){$('status').textContent=text;$('status').className=failure?'error':'';}
async function api(path,method='GET',body){
 const r=await fetch(path,{method,cache:'no-store',...(body?{headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})});
 const x=await r.json();
 if(!r.ok)throw Error(typeof x.detail==='string'?x.detail:'Request failed ('+r.status+'). Check the submitted fields.');
 return x;
}
function choose(which){current=which;if(!cases[which])return;$('amount').value=(cases[which].transaction_amt*INR_PER_MODEL_UNIT).toFixed(2);$('product').value=cases[which].product_cd;}
function explain(details){
 const l=element('ul',undefined,'reason-list');
 for(const reason of details)l.append(element('li',reason.feature.replaceAll('_',' ')+': '+(reason.direction==='increases_risk'?'raised':'lowered')+' raw model score ('+Number(reason.shap_value).toFixed(3)+')'));
 return l;
}
async function loadQueue(){
 const area=$('queue');
 try{
  const data=await api('/alerts?limit=15');
  area.replaceChildren();
  if(!data.count)area.append(element('p','Nothing flagged yet. Score the Review example to start.','muted'));
  for(const tx of data.alerts){
   const row=element('div',undefined,'alert');
   row.append(element('strong','Transaction #'+tx.transaction_id+' · '+money(tx.transaction_amt)));
   row.append(element('span','Score '+tx.score.toFixed(3)+' · '+(statuses[tx.review_status]||tx.review_status)));
   if(tx.reviewer)row.append(element('p','Reviewed by '+tx.reviewer,'muted'));
   const actions=element('div',undefined,'actions');
   for(const [key,title] of [['confirmed_fraud','Confirm fraud'],['false_alarm','Mark false alarm'],['pending','Set pending']]){
    const b=element('button',title,'secondary');b.type='button';b.disabled=tx.review_status===key;
    b.addEventListener('click',async()=>{b.disabled=true;try{await api('/alerts/'+tx.prediction_id,'PATCH',{status:key,reviewer:'demo analyst'});await loadQueue();}catch(e){status(e.message,true);b.disabled=false;}});
    actions.append(b);
   }
   row.append(actions);area.append(row);
  }
 }catch(e){area.replaceChildren(element('p','Queue unavailable: '+e.message,'muted'));}
}
async function loadEvidence(){
 try{
  const m=await api('/demo/benchmark'), x=m.test_metrics.xgboost_final, a=m.test_metrics.xgboost_no_engineered_features;
  const cards=$('metric-cards');
  for(const [label,value] of [['Held-out transactions',m.dataset.test_rows.toLocaleString()],['Precision at 1% alert budget',pct(x.precision_at_1pct)],['Confirmed positives flagged',x.tp_at_k.toLocaleString()+' / '+x.k_flagged.toLocaleString()]]){
   const d=element('div');d.append(element('strong',value),element('span',label));cards.append(d);
  }
  for(const [k,label] of Object.entries(labels)){
   const d=m.test_metrics[k],tr=element('tr');tr.append(element('th',label),element('td',d.pr_auc.toFixed(3)),element('td',pct(d.precision_at_1pct)),element('td',pct(d.recall_at_1pct)));$('metrics-table').append(tr);
  }
  $('metric-note').textContent='The simpler XGBoost ablation scored higher on held-out average precision ('+a.pr_auc.toFixed(3)+' vs. '+x.pr_auc.toFixed(3)+'). The separately tuned cost threshold flagged '+pct(m.cost_thresholding.test_at_validation_threshold.alert_rate)+' of test rows; it is not the 1% alert-budget result.';
 }catch(e){$('metric-note').textContent='Benchmark unavailable: '+e.message;}
}
$('routine').addEventListener('click',()=>choose('routine'));$('review').addEventListener('click',()=>choose('review'));$('refresh').addEventListener('click',loadQueue);
$('score-form').addEventListener('submit',async e=>{
 e.preventDefault();if(busy)return;busy=true;$('score').disabled=true;status('Scoring…');
 try{
  const snapshot=await api('/demo/scenarios');const preset=snapshot.cases[current];
  const payload={...preset,transaction_id:snapshot.next_id,transaction_dt:snapshot.next_time,transaction_amt:Number($('amount').value)/INR_PER_MODEL_UNIT,product_cd:$('product').value};
  const x=await api('/score','POST',payload);
  const body=$('scored');body.hidden=false;
  body.replaceChildren(element('strong',x.is_flagged?'Flagged for manual review':'Below the alert threshold'),
   element('p','Risk score '+x.score.toFixed(3)+' · threshold '+x.threshold_used.toFixed(3)+' · '+x.model_version),
   explain(x.reasons));
  status('Transaction #'+x.transaction_id+' scored and saved.');await loadQueue();
 }catch(e){status(e.message,true);}
 finally{busy=false;$('score').disabled=false;}
});
async function initialise(){
 $('score').disabled=true;
 try{
  const s=await api('/demo/scenarios');cases=s.cases;choose(current);
  const ready=await api('/ready');status('Ready · '+ready.model_version);$('score').disabled=false;
 }catch(e){status(e.message,true);}
 await Promise.all([loadQueue(),loadEvidence()]);
}
initialise();
