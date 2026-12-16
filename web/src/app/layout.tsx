import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";
import { MarketProvider } from "@/components/market-context";
import { AccountGate } from "@/components/account";
import { Motion } from "@/components/motion";
import { Nav } from "@/components/nav";

const inter = Inter({ subsets: ["latin"], variable: "--font-inter" });
const mono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-jetbrains" });

export const metadata: Metadata = {
  title: "MonteCarlo Lab",
  description: "Variance-reduced Monte Carlo forecasts and a reinforcement-learning trading advisor that only advises.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${inter.variable} ${mono.variable}`}>
      <body>
        <Motion><AccountGate><MarketProvider>
          <div className="glow" aria-hidden="true" />
          <div className="relative z-10">
            <Nav />
            <main className="mx-auto max-w-7xl px-4 pb-16 pt-6 md:px-6">{children}</main>
            <footer className="mx-auto max-w-7xl px-4 pb-10 text-xs text-muted md:px-6">
              Model-based forecasts and suggestions, not financial advice. The app never places orders. Prices are
              replayed stored SIP bars or IEX real-time bars; numerical (simulation) error and model uncertainty are
              shown separately.
            </footer>
          </div>
        </MarketProvider></AccountGate></Motion>
      </body>
    </html>
  );
}
