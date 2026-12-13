import {predict,presets,threshold,comparisons} from './engine.mjs';
import {toINR,toModelAmount,formatINR} from './currency.mjs';
const $=id=>document.getElementById(id),key='fraud-workbench-example-v1';
let selected='routine', items=[];
try{items=JSON.parse(sessionStorage.getItem(key)||'[]');if(!Array.isArray(items))items=[];}catch{}
const statusText={Pending:'Pending',Confirmed:'Confirmed fraud',FalseAlarm:'False alarm'};
function el(tag,label,cls){const n=document.createElement(tag);if(label!==undefined)n.textContent=String(label);if(cls)n.className=cls;return n;}
function save(){try{sessionStorage.setItem(key,JSON.stringify(items));}catch{}}
function queue(){
 const q=$('queue');q.replaceChildren();
 if(!items.length)q.append(el('p','No alerts yet. Run the Review example.','placeholder'));
 for(const item of [...items].sort((a,b)=>b.score-a.score)){
  const row=el('div',undefined,'alert');
  row.append(el('strong','Example #'+item.id+' · '+formatINR(item.transaction_amt)),el('span','Score '+item.score.toFixed(3)+' · '+statusText[item.status]));
  const actions=el('div',undefined,'queue-actions');
  for(const [state,name] of Object.entries(statusText)){
   const b=el('button',name);b.type='button';b.disabled=state===item.status;
   b.addEventListener('click',()=>{item.status=state;save();queue();});actions.append(b);
  }
  row.append(actions);q.append(row);
 }
}
function select(name){
 selected=name;$('amount').value=toINR(presets[name].transaction_amt).toFixed(2);
 for(const id of ['routine','review'])$(id).setAttribute('aria-pressed',id===name);
}
for(const id of ['routine','review'])$(id).addEventListener('click',()=>select(id));
$('reset').addEventListener('click',()=>{items=[];save();queue();$('decision').replaceChildren(el('p','Demo cleared. Choose a case to start again.','placeholder'));});
$('scenario').addEventListener('submit',e=>{
 e.preventDefault();
 const rupees=Number($('amount').value);
 if(!Number.isFinite(rupees)||rupees<90||rupees>900000)return;
 const amount=toModelAmount(rupees);
 const row={...presets[selected],transaction_amt:amount};
 const {score,flagged}=predict(row),section=el('div',undefined,'decision');
 section.append(el('strong',flagged?'Flagged for manual review':'Below the alert threshold'),el('span','Score '+score.toFixed(3)+' · threshold '+threshold.toFixed(3)));
 const factors=comparisons(row);
 if(factors.length){
  const list=el('ul',undefined,'reason');
  for(const f of factors){
   const magnitude=Math.abs(100*f.change);
   const value=magnitude.toFixed(1);
   list.append(el('li',f.name+': '+(magnitude<.05?'little change':(f.change>0?'raised':'lowered')+' score by '+value+' pts')));
  }
  section.append(el('p','Compared one input at a time with the routine case. These differences are not additive or proof of causation.','fine'),list);
 }
 $('decision').replaceChildren(section);
 if(flagged){items.unshift({id:1+Math.max(0,...items.map(x=>x.id)),score,transaction_amt:amount,status:'Pending'});items=items.slice(0,20);save();queue();}
});
select('routine');queue();
