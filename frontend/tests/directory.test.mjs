import test from "node:test";
import assert from "node:assert/strict";
import {parseDirectory,search} from "../src/lib/directory.mjs";
test("rejects partial catalogues and ignores scripts",()=>{
 const page = '<p>100 Schemes from 2 Ministries</p><script>hidden</script>'+["Education","Health"].map(m=>'<h3>'+m+' : 50 Schemes</h3><ol>'+'<li>PM-KISAN</li>'.repeat(50)+'</ol>').join("");
 const rows=parseDirectory(page);
 assert.equal(search(rows,"pmkisan Health").length,50);
 assert.throws(()=>parseDirectory(page.replace("<li>PM-KISAN</li>","")));
 assert.throws(()=>parseDirectory("Access denied"));
});
