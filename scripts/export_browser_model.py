"""Export the generated-data demo to a browser-executable, non-pickle model."""
import argparse,json,math
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd

from fraud_detection.demo.synthetic_data import CASE_INPUTS,train_demo

RAW_NAMES={"transaction_amt":"TransactionAmt","product_cd":"ProductCD","card1":"card1","card2":"card2",
           "addr1":"addr1","p_emaildomain":"P_emaildomain","r_emaildomain":"R_emaildomain"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest",type=Path,required=True)
    p.add_argument("--test-vectors",type=Path)
    args=p.parse_args()
    with TemporaryDirectory(prefix="export-synthetic-fraud-") as scratch:
        path=train_demo(scratch)
        prep=joblib.load(path/"preprocessor.joblib")
        bundle=joblib.load(path/"model_bundle.joblib")
        model=bundle["model"]
        booster=model.get_booster()
        parameters=json.loads(booster.save_config())["learner"]["learner_model_param"]
        base=float(parameters["base_score"])
        features=[]
        for name in bundle["feature_names"]:
            if name in prep.num_cols_:
                features.append({"kind":"number","field":name,"default":prep.num_medians_[name]})
            else:
                field,kind=name.rsplit("_",1)
                lookup=(prep.cat_mappings_ if kind=="ord" else prep.cat_freqs_)[field]
                features.append({"kind":"categorical","field":field,"values":lookup})
        export={"schema":1,"baseMargin":math.log(base/(1-base)),"threshold":bundle["threshold"],
                "features":features,"fieldNames":RAW_NAMES,"cases":CASE_INPUTS,"trees":[json.loads(x) for x in booster.get_dump(dump_format="json")]}
        args.dest.parent.mkdir(parents=True,exist_ok=True)
        args.dest.write_text("export const model = "+json.dumps(export,allow_nan=False,separators=(",",":"))+";\n",encoding="utf-8")
        if args.test_vectors:
            rows=[{**case,"transaction_amt":n,"product_cd":kind} for case in CASE_INPUTS.values()
                  for n in (4.,"27.50",40.,85.,250.,310.,311.,569.,571.,930.25,1055.,1600.) for kind in ("W","C","H")]
            for row in rows:row["transaction_amt"]=float(row["transaction_amt"])
            df=pd.DataFrame([{RAW_NAMES[k]:v for k,v in row.items()} for row in rows])
            preds=model.predict_proba(prep.transform(df,use_engineered=False))[:,1]
            args.test_vectors.write_text(json.dumps([{"input":row,"expected":float(pred),"flagged":bool(pred>=bundle["threshold"])} for row,pred in zip(rows,preds,strict=True)]),encoding="utf-8")
if __name__=="__main__":main()
