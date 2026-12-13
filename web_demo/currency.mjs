// Fixed illustrative scale for the synthetic demo, not a live exchange rate.
export const INR_PER_MODEL_UNIT=90;
export const toINR=amount=>Math.round(amount*INR_PER_MODEL_UNIT*100)/100;
export const toModelAmount=rupees=>rupees/INR_PER_MODEL_UNIT;
const formatter=new Intl.NumberFormat('en-IN',{style:'currency',currency:'INR'});
export const formatINR=modelAmount=>formatter.format(toINR(modelAmount));
