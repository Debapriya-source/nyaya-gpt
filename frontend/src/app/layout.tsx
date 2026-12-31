import "./globals.css";
export const metadata = {
  title: "NyayaGPT · Your personal legal guide",
  description: "Explore Indian legal information and government schemes.",
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="c">{children}</body>
    </html>
  );
}
