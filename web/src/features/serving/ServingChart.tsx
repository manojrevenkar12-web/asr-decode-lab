import { useState } from "react";
import type { ServingRow } from "../../shared/data/report";
import { ms } from "../../shared/format";
import s from "./Serving.module.css";

const W = 560;
const H = 240;
const M = { l: 56, r: 120, t: 28, b: 36 };
const POLICIES = [
  { id: "one at a time", color: "var(--one)", short: "One at a time" },
  { id: "dynamic batching", color: "var(--batched)", short: "Dynamic batching" },
];

export function ServingChart({ rows }: { rows: ServingRow[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const rates = [...new Set(rows.map((r) => r.rate))].sort((a, b) => a - b);
  if (!rates.length) return null;
  const max = Math.max(...rows.map((r) => r.p99_ms));
  const raw = Math.max(50, max) / 4;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = ([1, 2, 2.5, 5, 10].find((m) => m * mag >= raw) ?? 10) * mag;
  const top = step * 4;
  const x = (i: number) => M.l + (i * (W - M.l - M.r)) / Math.max(1, rates.length - 1);
  const y = (v: number) => M.t + (H - M.t - M.b) * (1 - v / top);
  const ticks = Array.from({ length: 5 }, (_, i) => step * i);
  const at = (p: string, rate: number) => rows.find((r) => r.policy === p && r.rate === rate);
  return (
    <div className={s.wrap}>
      <div className={s.legend}>
        {POLICIES.map((p) => (
          <span key={p.id} className={s.key}>
            <span className={s.sw} style={{ background: p.color }} />
            {p.short}
          </span>
        ))}
      </div>
      <svg
        className={s.svg}
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label="p99 latency against load, one request at a time against dynamic batching"
        onMouseLeave={() => setHover(null)}
        onMouseMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          const px = ((e.clientX - box.left) / box.width) * W;
          let best = 0;
          rates.forEach((_, i) => {
            if (Math.abs(x(i) - px) < Math.abs(x(best) - px)) best = i;
          });
          setHover(best);
        }}
      >
        {ticks.map((t) => (
          <g key={t}>
            <line className={s.grid} x1={M.l} x2={W - M.r} y1={y(t)} y2={y(t)} />
            <text className={s.axis} x={M.l - 8} y={y(t) + 4} textAnchor="end">
              {t}
            </text>
          </g>
        ))}
        <text className={s.axis} x={M.l - 8} y={12} textAnchor="end">
          p99 ms
        </text>
        {rates.map((r, i) => (
          <text key={r} className={s.axis} x={x(i)} y={H - M.b + 18} textAnchor="middle">
            {r} req/s
          </text>
        ))}
        {hover !== null && <line x1={x(hover)} x2={x(hover)} y1={M.t} y2={H - M.b} stroke="var(--ink-muted)" strokeDasharray="3 3" />}
        {POLICIES.map((p) => {
          const pts = rates.map((r, i) => ({ i, v: at(p.id, r)?.p99_ms ?? 0 }));
          const last = pts[pts.length - 1];
          return (
            <g key={p.id}>
              <polyline fill="none" stroke={p.color} strokeWidth={2} points={pts.map((q) => `${x(q.i)},${y(q.v)}`).join(" ")} />
              {pts.map((q) => (
                <circle key={q.i} cx={x(q.i)} cy={y(q.v)} r={hover === q.i ? 5.5 : 4} fill={p.color} stroke="var(--panel)" strokeWidth={2} />
              ))}
              {last && (
                <text x={x(last.i) + 10} y={y(last.v) + 4} fontSize={12} fill="var(--ink)">
                  {p.short}
                </text>
              )}
            </g>
          );
        })}
      </svg>
      {hover !== null && rates[hover] !== undefined && (
        <div className={s.tip} style={{ left: `${(x(hover) / W) * 100}%`, top: "12%" }}>
          {rates[hover]} req/s: {POLICIES.map((p) => `${p.short.toLowerCase()} p99 ${ms(at(p.id, rates[hover] ?? 0)?.p99_ms ?? 0)}`).join(", ")}
        </div>
      )}
    </div>
  );
}
