import Evaluation from "./run";
export const metadata={title:"Routing evaluation · NyayaGPT",robots:{index:false,follow:false}};
export default function Page(){
  const local=process.env.NYAYA_LOCAL==="1"&&!process.env.VERCEL;
  return <Evaluation local={local}/>;
}

