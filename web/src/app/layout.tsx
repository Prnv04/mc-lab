import type { Metadata } from "next";
import { Archivo, JetBrains_Mono } from "next/font/google";
import "./globals.css";
import { MarketProvider } from "@/components/market-context";
import { AccountGate } from "@/components/account";
import { Motion } from "@/components/motion";
import { Nav } from "@/components/nav";

const archivo = Archivo({ subsets: ["latin"], axes: ["wdth"], variable: "--font-archivo" });
const mono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-jetbrains" });

export const metadata: Metadata = {
  title: "MonteCarlo Lab",
  description: "Variance-reduced Monte Carlo forecasts and a reinforcement-learning trading advisor that only advises.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${archivo.variable} ${mono.variable}`}>
      <body>
        <Motion><AccountGate><MarketProvider>
          <div className="glow" aria-hidden="true" />
          <div className="relative z-10">
            <Nav />
            <main className="mx-auto max-w-[1360px] px-4 pb-20 pt-8 md:px-8">{children}</main>
            <footer className="mx-auto max-w-[1360px] px-4 pb-10 md:px-8"><p className="max-w-3xl border-t border-border pt-6 text-xs leading-relaxed text-muted">
              Model-based forecasts and suggestions, not financial advice. The app never places orders. Prices are
              replayed stored SIP bars or IEX real-time bars; numerical (simulation) error and model uncertainty are
              shown separately.
            </p>
            </footer>
          </div>
        </MarketProvider></AccountGate></Motion>
      </body>
    </html>
  );
}
