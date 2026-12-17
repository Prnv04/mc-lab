"use client";

import { useEffect, useRef, useState } from "react";

export function Card({ title, info, children, className = "" }: {
  title?: string;
  info?: string;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <section className={`card min-w-0 p-4 ${className}`}>
      {title && (
        <h2 className="mb-3 flex items-center gap-2 text-sm font-medium text-muted">
          {title}
          {info && <Info text={info} />}
        </h2>
      )}
      {children}
    </section>
  );
}

export function Info({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  return (
    <span className="relative inline-flex">
      <button
        type="button"
        aria-label="How this is computed"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        onBlur={() => setOpen(false)}
        className="flex h-4 w-4 items-center justify-center rounded-full border border-border text-[10px] text-muted hover:text-text"
      >
        i
      </button>
      {open && (
        <span role="tooltip" className="fixed inset-x-4 bottom-4 z-50 rounded-lg border border-border bg-surface-2 p-3 text-xs font-normal leading-relaxed text-text shadow-xl sm:absolute sm:inset-x-auto sm:bottom-auto sm:left-6 sm:top-0 sm:w-72">
          {text}
        </span>
      )}
    </span>
  );
}

/** A number that flashes green or red when it changes (direction also shown by the caller with signs/arrows). */
export function Flash({ value, children, className = "" }: { value: number; children: React.ReactNode; className?: string }) {
  const prev = useRef(value);
  const [cls, setCls] = useState("");
  useEffect(() => {
    if (value !== prev.current) {
      setCls(value > prev.current ? "flash-up" : "flash-down");
      prev.current = value;
      const id = setTimeout(() => setCls(""), 900);
      return () => clearTimeout(id);
    }
  }, [value]);
  return <span className={`num ${cls} ${className}`}>{children}</span>;
}

export function Change({ value, pctValue }: { value: number; pctValue: number }) {
  const up = value > 0;
  const flat = value === 0;
  return (
    <span className={`num ${flat ? "text-muted" : up ? "text-up-soft" : "text-down-soft"}`}>
      <span aria-hidden="true">{flat ? "■" : up ? "▲" : "▼"}</span>{" "}
      {up ? "+" : flat ? "" : "-"}
      {Math.abs(value).toFixed(2)} ({up ? "+" : flat ? "" : "-"}
      {Math.abs(100 * pctValue).toFixed(2)}%)
      <span className="sr-only">{up ? " up" : flat ? " unchanged" : " down"} on the day</span>
    </span>
  );
}

export function Stat({ label, value, sub, info }: { label: string; value: React.ReactNode; sub?: React.ReactNode; info?: string }) {
  return (
    <div className="card p-4">
      <div className="mb-1 flex items-center gap-2 text-xs text-muted">
        {label}
        {info && <Info text={info} />}
      </div>
      <div className="num text-xl font-semibold">{value}</div>
      {sub && <div className="mt-1 text-xs text-muted">{sub}</div>}
    </div>
  );
}

export function Skeleton({ className = "" }: { className?: string }) {
  return <div className={`skeleton ${className}`} aria-hidden="true" />;
}

export function Tabs<T extends string>({ value, options, onChange, label }: {
  value: T;
  options: { value: T; label: string }[];
  onChange: (v: T) => void;
  label: string;
}) {
  return (
    <div role="tablist" aria-label={label} className="inline-flex rounded-lg border border-border bg-surface p-0.5 text-sm">
      {options.map((o) => (
        <button
          key={o.value}
          role="tab"
          aria-selected={value === o.value}
          onClick={() => onChange(o.value)}
          className={`shrink-0 whitespace-nowrap rounded-md px-3 py-1 transition-colors ${value === o.value ? "bg-surface-2 text-text" : "text-muted hover:text-text"}`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function ErrorNote({ text }: { text: string }) {
  return <div className="rounded-lg border border-down/40 bg-down/10 p-3 text-sm text-down-soft">{text}</div>;
}
