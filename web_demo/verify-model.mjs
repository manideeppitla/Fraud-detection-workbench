import fs from 'node:fs';
import assert from 'node:assert/strict';
import {predict,presets} from './engine.mjs';
import {toINR,toModelAmount,formatINR} from './currency.mjs';
const samples=JSON.parse(fs.readFileSync('model-vectors.json','utf8'));
assert.equal(formatINR(presets.routine.transaction_amt),'₹2,475.00');
assert.equal(formatINR(presets.review.transaction_amt),'₹83,722.50');
let max=0;
for(const v of samples){
 const p=predict({...v.input,transaction_amt:toModelAmount(toINR(v.input.transaction_amt))});
 max=Math.max(max,Math.abs(p.score-v.expected));
 assert.ok(Math.abs(p.score-v.expected)<1e-5);
 assert.equal(p.flagged,v.flagged);
}
assert.equal(predict(presets.routine).flagged,false);
assert.equal(predict(presets.review).flagged,true);
console.log(samples.length+' browser predictions match Python XGBoost. Max absolute error: '+max);
