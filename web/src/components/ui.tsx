"use client";

import { useEffect, useRef, useState } from "react";

/** The app's mark: one price, fanning out. */
export function Mark() {
  return (
    <svg viewBox="0 0 26 22" className="h-[18px] w-[22px]" aria-hidden="true" fill="none" strokeWidth="2.2" strokeLinecap="round">
      <path d="M3 11 Q13 8.5 24 2 M3 11 H24 M3 11 Q13 13.5 24 20" stroke="var(--color-accent)" />
      <circle cx="3" cy="11" r="2.6" fill="var(--color-text)" />
    </svg>
  );
}

/** The title block every page starts with. */
export function PageHead({ title, children }: { title: string; children?: React.ReactNode }) {
  return (
    <div className="pb-2">
      <h1 className="display text-3xl sm:text-4xl">{title}</h1>
      {children && <p className="mt-3 max-w-[72ch] leading-relaxed text-muted">{children}</p>}
    </div>
  );
}

export function Card({ title, info, children, className = "" }: {
  title?: string;
  info?: string;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <section className={`card min-w-0 p-4 sm:p-5 ${className}`}>
      {title && (
        <h2 className="mb-4 flex items-center gap-2 font-semibold">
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
        className="flex h-4 w-4 items-center justify-center rounded-full border border-line text-[10px] font-normal text-muted hover:border-accent hover:text-text"
      >
        i
      </button>
      {open && (
        <span role="tooltip" className="fixed inset-x-4 bottom-4 z-50 rounded-lg border border-line bg-surface-2 p-3 text-xs font-normal leading-relaxed text-text shadow-xl sm:absolute sm:inset-x-auto sm:bottom-auto sm:left-6 sm:top-0 sm:w-72">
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

/** One figure. Put several in a `stats` grid, which draws the panel around them. */
export function Stat({ label, value, sub, info }: { label: string; value: React.ReactNode; sub?: React.ReactNode; info?: string }) {
  return (
    <div className="p-4 sm:p-5">
      <div className="mb-1.5 flex items-center gap-2 text-xs text-muted">
        {label}
        {info && <Info text={info} />}
      </div>
      <div className="num text-xl font-semibold sm:text-[1.4rem]">{value}</div>
      {sub && <div className="mt-1.5 text-xs leading-relaxed text-muted">{sub}</div>}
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
    <div role="tablist" aria-label={label} className="inline-flex rounded-lg border border-line bg-bg p-0.5 text-sm">
      {options.map((o) => (
        <button
          key={o.value}
          role="tab"
          aria-selected={value === o.value}
          onClick={() => onChange(o.value)}
          className={`shrink-0 whitespace-nowrap rounded-md px-3 py-1 transition-colors ${value === o.value ? "bg-accent/20 font-medium text-text" : "text-muted hover:text-text"}`}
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
