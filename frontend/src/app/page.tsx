import Guide from "../components/Guide";
export default function Home() {
  return (
    <Guide
      cloud={Boolean(
        process.env.GROQ_API_KEY &&
          process.env.GROQ_MODEL &&
          (process.env.NYAYA_ACCESS_CODE?.length ?? 0) >= 20,
      )}
    />
  );
}
