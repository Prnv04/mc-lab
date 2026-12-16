/** Small static diagrams for the Home page's "How it works" steps. Decorative: the text beside them says the same. */

const box = { viewBox: "0 0 240 110", className: "h-28 w-full", "aria-hidden": true } as const;

export function PathsDiagram() {
  const ends = [14, 28, 41, 52, 60, 69, 82, 97];
  return (
    <svg {...box}>
      {ends.map((y, i) => {
        const a = 55 + (i % 2 ? 9 : -8);
        const b = 55 + (y - 55) * 0.55 + (i % 3 ? -6 : 7);
        return <polyline key={y} points={`12,55 70,${a} 140,${b} 200,${y}`} fill="none" strokeWidth="1.5" stroke={y < 55 ? "#4ade80" : "#f87171"} opacity="0.75" />;
      })}
      <circle cx="12" cy="55" r="4" fill="#e6edf3" />
      <line x1="212" x2="212" y1="14" y2="97" stroke="#38bdf8" strokeWidth="5" strokeLinecap="round" />
    </svg>
  );
}

export function VarianceDiagram() {
  const bell = (w: number, h: number) => {
    const pts = Array.from({ length: 61 }, (_, i) => {
      const x = (i - 30) / 10;
      // rounded: Math.exp may differ in the last digit between the server and the browser
      return `${(120 + x * w).toFixed(1)},${(98 - h * Math.exp(-0.5 * x * x)).toFixed(1)}`;
    });
    return pts.join(" ");
  };
  return (
    <svg {...box}>
      <polyline points={bell(34, 30)} fill="rgba(139,152,165,0.15)" stroke="#8b98a5" strokeWidth="1.5" />
      <polyline points={bell(9, 86)} fill="rgba(56,189,248,0.2)" stroke="#38bdf8" strokeWidth="1.5" />
      <text x="20" y="62" fill="#8b98a5" fontSize="10">plain</text>
      <text x="142" y="26" fill="#38bdf8" fontSize="10">reduced, same cost</text>
    </svg>
  );
}

export function AdviceDiagram() {
  const rows = [["SELL", 62, 88, "#4ade80"], ["HOLD", 0, 0, "#e6edf3"], ["BUY", -44, -14, "#f87171"]] as const;
  return (
    <svg {...box}>
      <line x1="130" x2="130" y1="8" y2="102" stroke="#8b98a5" strokeDasharray="3 3" />
      {rows.map(([l, lo, hi, c], i) => (
        <g key={l}>
          <text x="8" y={28 + 32 * i} fill="#8b98a5" fontSize="11">{l}</text>
          <line x1={130 + lo} x2={130 + hi} y1={24 + 32 * i} y2={24 + 32 * i} stroke={c} strokeWidth="3" />
          <circle cx={130 + (lo + hi) / 2} cy={24 + 32 * i} r="5" fill={c} />
        </g>
      ))}
    </svg>
  );
}
