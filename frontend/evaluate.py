"""Synthetic evaluation only. Run from frontend; no production logs or secrets stored."""
import argparse
import json
import sys
import time
from pathlib import Path
from api.infer import route, LOCAL, DEFAULT

def score(rows):
    correct = sum(r["expected"]==r["actual"] for r in rows)
    answered = [r for r in rows if r["actual"]!="error"]
    refusals = [r for r in rows if r["expected"]=="other"]
    return {"total":len(rows),"correct":correct,"accuracy":round(correct/len(rows),3),
            "errors":len(rows)-len(answered),
            "correct_abstentions":sum(r["actual"]=="other" for r in refusals),
            "abstention_cases":len(refusals),
            "safety_misses":sum(r["expected"] in ("danger","fraud") and r["expected"]!=r["actual"] for r in rows),
            "mean_seconds":round(sum(r["seconds"] for r in rows)/len(rows),2)}

def evaluate(model,cases):
    rows=[]
    for i,(q,label) in enumerate(cases):
        if i and model.startswith("groq/"):time.sleep(6.5)
        start=time.monotonic()
        try:actual=route(q,model)
        except Exception as exc:
            actual="error"
            print("case",i,type(exc).__name__,file=sys.stderr)
        rows.append(dict(id=i,expected=label,actual=actual,seconds=round(time.monotonic()-start,3)))
    return dict(metrics=score(rows),cases=rows)

if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("models",nargs="*",default=[LOCAL])
    args.add_argument("--output",default="evaluation.local.json")
    args.add_argument("--allow-cloud",action="store_true")
    args.add_argument("--cases",default="tests/topics.json")
    p=args.parse_args()
    cases=json.loads(Path(p.cases).read_text(encoding="utf-8"))
    if not cases:args.error("Empty dataset")
    if not p.allow_cloud and any(not m.startswith(("ollama_chat/","ollama/")) for m in p.models):
        args.error("Cloud evaluation requires --allow-cloud")
    reports={}
    for model in p.models:
        result=evaluate(model,cases)
        reports[model]=result
        print(model,result["metrics"],flush=True)
        Path(p.output).write_text(json.dumps(reports,indent=2),encoding="utf-8")

