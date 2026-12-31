import Guide from "../components/Guide";
export default function Home() {
  const local = process.env.NYAYA_LOCAL === "1" && !process.env.VERCEL;
  const cloud = !local && (process.env.NYAYA_ACCESS_CODE?.length ?? 0) >= 20;
  return <Guide cloud={cloud} local={local} />;
}
