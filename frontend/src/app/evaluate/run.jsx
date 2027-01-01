"use client";

import { useRef, useState } from "react";
import Link from "next/link";
import cases from "../../../tests/topics.json";
import { retrieve } from "../../lib/retrieve.mjs";

export default function Evaluation({local}) {
  const controller = useRef(null);
  const [rows, setRows] = useState([]);
  const [status, setStatus] = useState("Ready");
  const running=status==="Running";
  const hits=rows.filter(r=>r.actual===r.expected).length;
  const errors=rows.filter(r=>r.actual==="error").length;
  const misses=rows.filter(r=>["danger","fraud"].includes(r.expected)&&r.actual!==r.expected).length;
  async function run(event){
    event.preventDefault();
    if(controller.current)return;
    const form=event.currentTarget;
    const code=local?"":form.elements.pilot.value.trim();
    const model=form.elements.source.value==="model";
    if(model&&!local&&!code){setStatus("Enter a pilot code for cloud inference.");return;}
    const abort=new AbortController();
    controller.current=abort;
    setRows([]);
    setStatus("Running");
    try{
      for(const [id,[question,expected]] of cases.entries()){
        if(model&&!local&&id>0)await new Promise(r=>setTimeout(r,6600));
        if(abort.signal.aborted)return;
        const start=performance.now();
        let actual="error",failure="";
        if(!model)actual=retrieve(question).key;
        else{
          try{
            const response=await fetch(local?"/api/topic":"/api/infer",{
              method:"POST",cache:"no-store",
              headers:{"Content-Type":"application/json",...(local?{}:{Authorization:"Bearer "+code})},
              body:JSON.stringify({question}),
              signal:AbortSignal.any([abort.signal,AbortSignal.timeout(local?105000:58000)])
            });
            if(!response.ok)failure="HTTP "+response.status;
            else actual=(await response.json()).topic||"error";
          }catch{failure="Connection or timeout";}
        }
        if(abort.signal.aborted)return;
        const row={id,expected,actual,seconds:Number(((performance.now()-start)/1000).toFixed(3))};
        setRows(prev=>[...prev,row]);
        if(failure){setStatus("Incomplete · "+failure);return;}
      }
      setStatus("Completed");
    }finally{
      if(abort.signal.aborted)setStatus("Stopped");
      controller.current=null;
    }
  }
  return <div className="wide" style={{margin:"40px auto"}}>
    <Link className="link" href="/">← NyayaGPT</Link>
    <h1 style={{marginTop:28}}>Routing evaluation</h1>
    <p>Compare topic selection on {cases.length} synthetic questions. This measures classification only. It cannot establish legal accuracy.</p>
    <form onSubmit={run}>
      <div className="fields">
        <label>Method<select name="source" disabled={running}><option value="rules">Built-in retrieval only</option><option value="model">{local?"Local Ollama":"Cloud pilot · Groq"} via LiteLLM</option></select></label>
        {!local&&<label>Cloud pilot access code<input name="pilot" type="password" autoComplete="off" disabled={running}/></label>}
      </div>
      <p>Model mode sends only the fixed test prompts, one at a time. A full cloud run uses {cases.length} requests. No chat history or matter notes are included.</p>
      <button className="action" disabled={running}>Run evaluation</button>{" "}
      {running&&<button type="button" className="outline" onClick={()=>controller.current?.abort()}>Stop</button>}
    </form>
    <div className="subtle" role="status">{status} · {rows.length}/{cases.length} attempted · {hits} correct · {errors} errors · {misses} safety misses</div>
    {rows.length>0&&<>
      <a className="link" href={"data:application/json;charset=utf-8,"+encodeURIComponent(JSON.stringify(rows,null,2))} download="routing.local.json">Download results</a>
      <div className="tablewrap"><table><thead><tr><th>Question</th><th>Expected</th><th>Returned</th><th>Seconds</th></tr></thead>
      <tbody>{rows.map(row=><tr key={row.id}><td>{cases[row.id][0]}</td><td>{row.expected}</td><td>{row.actual===row.expected?"✓ ":"✗ "}{row.actual}</td><td>{row.seconds}</td></tr>)}</tbody></table></div>
    </>}
  </div>;
}

