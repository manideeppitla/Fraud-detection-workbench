import {model} from './synthetic-model.mjs';
const own=(o,k)=>Object.hasOwn(o,k);
export const presets=model.cases;
export const threshold=model.threshold;
function featureVector(input){
 const record=Object.fromEntries(Object.entries(model.fieldNames).map(([k,v])=>[v,input[k]]));
 return model.features.map(x=> {
  const v=record[x.field];
  if(x.kind==='number')return Math.fround(typeof v==='number'&&Number.isFinite(v)?v:x.default);
  const k=v==null?'__MISSING__':String(v);
  return Math.fround(own(x.values,k)?x.values[k]:0);
 });
}
function vote(tree,row){
 while(!own(tree,'leaf')){
  const v=row[Number(tree.split.slice(1))];
  const child=Number.isFinite(v)?(v<Math.fround(tree.split_condition)?tree.yes:tree.no):tree.missing;
  tree=tree.children.find(c=>c.nodeid===child);
 }
 return Math.fround(tree.leaf);
}
export function predict(input){
 const row=featureVector(input);
 let margin=Math.fround(model.baseMargin);
 for(const tree of model.trees)margin=Math.fround(margin+vote(tree,row));
 const score=Math.fround(1/(1+Math.exp(-margin)));
 return {score,flagged:score>=threshold};
}
export function comparisons(input){
 const reference=presets.routine;
 const score=predict(input).score;
 const fields=[['transaction_amt','Transaction amount'],['product_cd','Product category'],['r_emaildomain','Billing domain']];
 return fields.filter(([k])=>input[k]!==reference[k]).map(([key,name])=>({
  name,change:score-predict({...input,[key]:reference[key]}).score
 })).sort((a,b)=>Math.abs(b.change)-Math.abs(a.change));
}
