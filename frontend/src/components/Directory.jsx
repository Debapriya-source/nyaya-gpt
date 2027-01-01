import { useState } from "react";
import { catalogue } from "../lib/schemes.mjs";
import { search, source } from "../lib/directory.mjs";

const starter = [
  ...catalogue.map(([name, description,,,,,,url]) => [name,description,url]),
  ["PM-KISAN","Farmer income support · Agriculture","https://pmkisan.gov.in/"],
  ["PMAY Urban","Urban housing","https://pmay-urban.gov.in/"],
  ["PMAY Gramin","Rural housing","https://pmayg.nic.in/"],
  ["PM Vishwakarma","Artisans and craftspeople","https://pmvishwakarma.gov.in/"],
  ["PM SVANidhi","Street vendors · Loans","https://pmsvanidhi.mohua.gov.in/"],
  ["Swami Vivekananda Merit-cum-Means Scholarship","West Bengal · Education","https://svmcm.wb.gov.in/"],
  ["Kanyashree Prakalpa","West Bengal · Girls’ education","https://www.wbkanyashree.gov.in/"],
  ["National Scholarship Portal","Education · Student scholarships","https://scholarships.gov.in/"],
];

export default function Directory() {
  const [data, setData] = useState(null);
  const [query, setQuery] = useState("");
  const [limit, setLimit] = useState(6);
  async function load() {
    setData({loading:true});
    try {
      const response = await fetch("/api/schemes");
      if (!response.ok) throw Error();
      setData(await response.json());
    } catch { setData({failed:true}); }
  }
  const matches = search([...starter,...(data?.rows || [])], query);
  return <section className="subtle">
    <label>Search schemes and official portals
      <input type="search" placeholder="Try pension, housing or West Bengal" value={query}
        onFocus={()=>{if (!data) load();}}
        onChange={e=>{setQuery(e.target.value); setLimit(6);}} />
    </label>
    <p style={{marginTop:10}} role="status">
      {data?.loading ? "Checking DBT Bharat…" : data?.checked ?
        data.snapshot ? "DBT Bharat unavailable. Showing a saved copy of the directory from "+new Date(data.checked).toLocaleDateString("en-IN") : "DBT Bharat directory fetched "+new Date(data.checked).toLocaleDateString("en-IN") :
        data?.failed ? "DBT Bharat unavailable. Showing saved links only. " : "Focus the search field to load the central directory. "}
      {data?.failed && <button type="button" className="link" onClick={load}>Retry</button>}
    </p>
    {(query.trim() || data) && <>
      <p>{matches.length} matches · Verify current eligibility on the official site.</p>
      {matches.slice(0,limit).map(([name, group, url],i)=>
        <div key={i} style={{padding:"10px 0",borderBottom:"1px solid #dad8e8",overflowWrap:"anywhere"}}>
          <a className="link" href={url} target="_blank" rel="noreferrer">{name} ↗</a>
          <div>{group}{url===source && " · DBT directory"}</div>
        </div>)}
      {matches.length>limit && <button type="button" className="link" onClick={()=>setLimit(limit+12)}>Show more</button>}
    </>}
    <div style={{marginTop:12}}><a className="link" href="https://www.myscheme.gov.in/" target="_blank" rel="noreferrer">Explore myScheme ↗</a> · <a className="link" href={source} target="_blank" rel="noreferrer">DBT Bharat ↗</a></div>
  </section>;
}
