import "./globals.css";
export const metadata = {
  title: "NyayaGPT · Your personal legal guide",
  description: "Explore Indian legal information and government schemes.",
  manifest: "/manifest.webmanifest",
  icons: {
    icon: [
      { url: "/brand/favicon-32.png", sizes: "32x32", type: "image/png" },
      { url: "/brand/favicon.svg", type: "image/svg+xml" },
    ],
    apple: [{ url: "/brand/apple-touch-icon.png", sizes: "180x180", type: "image/png" }],
  },
};
export const viewport = {
  themeColor: "#0B1F4D",
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="c">{children}</body>
    </html>
  );
}
