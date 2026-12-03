import { motion } from "framer-motion";
import type { LadderRow } from "../../shared/data/report";
import { ms, pct } from "../../shared/format";
import { dur, ease } from "../../shared/theme/motion";
import s from "./Ladder.module.css";

export function Ladder({ rows }: { rows: LadderRow[] }) {
  const max = Math.max(...rows.map((r) => r.ms_mean));
  const base = rows[0]?.ms_mean ?? 1;
  return (
    <div className={s.scroll}>
      <table className={s.table}>
        <caption className="sr-only">Every decoder at batch size 1, against the plain decoder</caption>
        <thead>
          <tr>
            <th scope="col">Decoder</th>
            <th scope="col">ms per utterance</th>
            <th scope="col" className={s.num}>
              Speed-up
            </th>
            <th scope="col" className={s.num}>
              Same transcript
            </th>
            <th scope="col" className={s.num}>
              Decoder passes
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.decoder}>
              <td className={s.label}>{r.label}</td>
              <td>
                <div className={s.track}>
                  <motion.div className={s.bar} initial={false} animate={{ width: `${(70 * r.ms_mean) / max}%` }} transition={{ duration: dur.standard, ease }} />
                  <span>{ms(r.ms_mean)}</span>
                </div>
              </td>
              <td className={s.num}>{(base / r.ms_mean).toFixed(2)}×</td>
              <td className={`${s.num} ${r.identical >= 1 ? s.ok : s.bad}`}>{pct(r.identical)}</td>
              <td className={s.num}>{r.decoder_passes_per_utt.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
