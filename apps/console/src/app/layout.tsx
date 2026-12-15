import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import Link from "next/link";
import { AccountMenu } from "@/components/account-menu";
import { RoleLinks } from "@/components/role-links";
import { Toaster } from "@/components/ui/sonner";
import "./globals.css";

// shadcn's globals.css reads --font-sans; next/font defines it here.
const geistSans = Geist({ variable: "--font-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "Moderation API console",
  description: "Keys, playground, usage and docs for the multilingual moderation API",
};

const NAV = [
  ["/playground", "Playground"],
  ["/keys", "Keys"],
  ["/usage", "Usage"],
  ["/docs", "Docs"],
  ["/evaluation", "Evaluation"],
] as const;

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}>
      <body className="min-h-full flex flex-col">
        <header className="border-b">
          <nav className="mx-auto flex max-w-5xl items-center gap-6 px-6 py-3 text-sm">
            <Link href="/" className="font-semibold">
              Moderation API
            </Link>
            {NAV.map(([href, label]) => (
              <Link key={href} href={href} className="text-muted-foreground hover:text-foreground">
                {label}
              </Link>
            ))}
            <RoleLinks />
            <AccountMenu />
          </nav>
        </header>
        <main className="mx-auto w-full max-w-5xl flex-1 px-6 py-8">{children}</main>
        <Toaster />
      </body>
    </html>
  );
}
