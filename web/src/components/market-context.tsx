"use client";

import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { get, Status, streamUrl } from "@/lib/api";

type Msg = Record<string, unknown> & { type: string };
type Listener = (m: Msg) => void;

type Ctx = {
  status: Status | null;
  apiDown: boolean;
  refreshStatus: () => void;
  setGlow: (changePct: number | null) => void;
  subscribe: (tickers: string[], sessions: string[]) => void;
  onMessage: (fn: Listener) => () => void;
};

const MarketCtx = createContext<Ctx | null>(null);

export function useMarket(): Ctx {
  const c = useContext(MarketCtx);
  if (!c) throw new Error("useMarket outside MarketProvider");
  return c;
}

export function MarketProvider({ children }: { children: React.ReactNode }) {
  const [status, setStatus] = useState<Status | null>(null);
  const [apiDown, setApiDown] = useState(false);
  const listeners = useRef(new Set<Listener>());
  const ws = useRef<WebSocket | null>(null);
  const subs = useRef<{ subscribe: string[]; sessions: string[] }>({ subscribe: [], sessions: [] });

  const refreshStatus = useCallback(() => {
    get<Status>("/status")
      .then((s) => {
        setStatus(s);
        setApiDown(false);
      })
      .catch(() => setApiDown(true));
  }, []);

  useEffect(() => {
    refreshStatus();
    const id = setInterval(refreshStatus, 5000);
    return () => clearInterval(id);
  }, [refreshStatus]);

  // one websocket per tab, reconnecting; replay messages also keep the clock fresh
  useEffect(() => {
    let closed = false;
    let retry: ReturnType<typeof setTimeout>;
    let failures = 0;
    let dropped = false;
    const connect = () => {
      const s = new WebSocket(streamUrl());
      ws.current = s;
      s.onopen = () => {
        s.send(JSON.stringify(subs.current));
        failures = 0;
        if (dropped) listeners.current.forEach((fn) => fn({ type: "reconnected" })); // pages refetch what they missed
        dropped = false;
      };
      s.onmessage = (e) => {
        const m = JSON.parse(e.data) as Msg;
        if (m.type === "replay") {
          setStatus((old) =>
            old && old.replay
              ? { ...old, minute: m.minute as number, replay: { ...old.replay, speed: m.speed as number, paused: m.paused as boolean } }
              : old,
          );
        }
        listeners.current.forEach((fn) => fn(m));
      };
      s.onclose = () => {
        if (closed) return;
        dropped = true;
        retry = setTimeout(connect, Math.min(1000 * 2 ** failures++, 30000));
      };
    };
    connect();
    return () => {
      closed = true;
      clearTimeout(retry);
      ws.current?.close();
    };
  }, []);

  const subscribe = useCallback((tickers: string[], sessions: string[]) => {
    subs.current = { subscribe: tickers, sessions };
    const s = ws.current;
    if (s && s.readyState === WebSocket.OPEN) s.send(JSON.stringify(subs.current));
  }, []);

  const onMessage = useCallback((fn: Listener) => {
    listeners.current.add(fn);
    return () => {
      listeners.current.delete(fn);
    };
  }, []);

  const setGlow = useCallback((changePct: number | null) => {
    const root = document.documentElement;
    if (changePct == null || Math.abs(changePct) < 0.0005) {
      root.style.setProperty("--glow-color", "100 116 139");
      root.style.setProperty("--glow-alpha", "0.12");
      return;
    }
    root.style.setProperty("--glow-color", changePct > 0 ? "22 163 74" : "220 38 38");
    // intensity grows with the size of the move, capped at a 3% move
    root.style.setProperty("--glow-alpha", (0.1 + 0.25 * Math.min(Math.abs(changePct) / 0.03, 1)).toFixed(3));
  }, []);

  return (
    <MarketCtx.Provider value={{ status, apiDown, refreshStatus, setGlow, subscribe, onMessage }}>
      {children}
    </MarketCtx.Provider>
  );
}
