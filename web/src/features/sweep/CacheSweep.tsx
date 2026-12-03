import { useState } from "react";
import type { SweepRow } from "../../shared/data/report";
import { ms } from "../../shared/format";
import s from "./CacheSweep.module.css";

const W = 560;
const H = 220;
const M = { l: 44, r: 16, t: 14, b: 40 };

/** Speed-up of a KV cache over recomputing the prefix, by output length. Bars start at 1x: at or below it the cache buys nothing. */
export function CacheSweep({ rows, measured }: { rows: SweepRow[]; measured: number | null }) {
  const [hover, setHover] = useState<number | null>(null);
  if (!rows.length) return null;
  const top = Math.max(2, Math.ceil(Math.max(...rows.map((r) => r.speedup))));
  const slot = (W - M.l - M.r) / rows.length;
  const y = (v: number) => M.t + (H - M.t - M.b) * (1 - (v - 1) / (top - 1));
  const ticks = Array.from({ length: top }, (_, i) => i + 1);
  const shown = hover === null ? null : rows[hover];
  return (
    <div className={s.wrap}>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="KV cache speed-up over recompute by number of generated tokens" onMouseLeave={() => setHover(null)}>
        {ticks.map((t) => (
          <g key={t}>
            <line className={t === 1 ? s.base : s.grid} x1={M.l} x2={W - M.r} y1={y(t)} y2={y(t)} />
            <text className={s.axis} x={M.l - 8} y={y(t) + 4} textAnchor="end">
              {t}×
            </text>
          </g>
        ))}
        {rows.map((r, i) => {
          const x = M.l + i * slot + slot * 0.22;
          const w = slot * 0.56;
          const h = Math.max(0, y(1) - y(Math.max(1, r.speedup)));
          return (
            <g key={r.tokens} onMouseEnter={() => setHover(i)} onFocus={() => setHover(i)} onBlur={() => setHover(null)} tabIndex={0} aria-label={`${r.tokens} tokens: ${r.speedup.toFixed(2)} times faster`}>
              <rect x={M.l + i * slot} y={M.t} width={slot} height={H - M.t - M.b} fill="transparent" />
              <path className={hover === i ? s.barOn : s.bar} d={`M${x},${y(1)} v${-Math.max(0, h - 4)} q0,-4 4,-4 h${w - 8} q4,0 4,4 v${Math.max(0, h - 4)} z`} />
              <text className={s.axis} x={x + w / 2} y={H - M.b + 18} textAnchor="middle">
                {r.tokens}
              </text>
            </g>
          );
        })}
        <text className={s.axis} x={W - M.r} y={H - 6} textAnchor="end">
          generated tokens
        </text>
      </svg>
      <p className={s.read} aria-live="polite">
        {shown
          ? `${shown.tokens} tokens: recompute ${ms(shown.recompute_ms)}, KV cache ${ms(shown.cache_ms)}, ${shown.speedup.toFixed(2)}× faster${shown.same_tokens ? ", same tokens" : ", tokens differ"}.`
          : measured !== null
            ? `On real digit strings (about 6 tokens) the cache measured ${measured.toFixed(2)}×. Hover a bar for the timings.`
            : "Hover a bar for the timings."}
      </p>
    </div>
  );
}
