import { motion, useReducedMotion } from "framer-motion";
import { useState } from "react";
import type { Example } from "../../shared/data/report";
import { ease } from "../../shared/theme/motion";
import s from "./TokenStrip.module.css";

/** One utterance: what was said, and how the speculative decoder wrote it. Draft digits the decoder accepted
 * arrive together, in one pass; the rest arrive one decoder step at a time. */
export function TokenStrip({ examples }: { examples: Example[] }) {
  const [pick, setPick] = useState(0);
  const reduce = useReducedMotion();
  const ex = examples[pick];
  if (!ex) return null;
  return (
    <div className={s.wrap}>
      <div className={s.pick} role="group" aria-label="Example utterance">
        {examples.map((_, i) => (
          <button key={i} type="button" aria-pressed={i === pick} onClick={() => setPick(i)}>
            Utterance {i + 1}
          </button>
        ))}
      </div>
      <div className={s.row}>
        <span className={s.who}>What was said</span>
        <span className={s.tiles}>
          {ex.reference.map((d, i) => (
            <span key={i} className={s.tile}>
              {d}
            </span>
          ))}
        </span>
      </div>
      <div className={s.row}>
        <span className={s.who}>What the model wrote</span>
        <span className={s.tiles} key={pick} aria-label={`Model transcript: ${ex.heard.join(" ")}; ${ex.draft_accepted} digits accepted from the draft in one pass`}>
          {ex.heard.map((d, i) => {
            const accepted = i < ex.draft_accepted;
            const delay = reduce ? 0 : accepted ? 0.05 : 0.35 + (i - ex.draft_accepted) * 0.18;
            return (
              <motion.span
                key={i}
                className={`${s.tile} ${accepted ? s.accepted : s.generated} ${ex.reference[i] !== d ? s.wrong : ""}`}
                initial={reduce ? false : { opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.22, ease, delay }}
              >
                {d}
              </motion.span>
            );
          })}
        </span>
      </div>
      <div className={s.legend}>
        <span className={s.key}>
          <span className={s.sw} style={{ background: "var(--accepted)" }} />
          accepted from the CTC draft in one decoder pass
        </span>
        <span className={s.key}>
          <span className={s.sw} style={{ background: "var(--generated)" }} />
          generated one decoder step at a time
        </span>
        <span className={s.key}>wavy underline: differs from what was said</span>
      </div>
    </div>
  );
}
