import type { Metadata } from "next";
import { Geist } from "next/font/google";
import "./globals.css";

// shadcn's globals.css reads --font-sans; next/font defines it here.
const geistSans = Geist({ variable: "--font-sans", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "Hate speech checker",
  description: "Check text or an image for hate speech and harassment",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${geistSans.variable} h-full antialiased`}>
      <body className="min-h-full">{children}</body>
    </html>
  );
}
