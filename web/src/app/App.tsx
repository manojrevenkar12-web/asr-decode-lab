import { useState } from "react";
import { Ladder } from "../features/ladder/Ladder";
import { ServingChart } from "../features/serving/ServingChart";
import { CacheSweep } from "../features/sweep/CacheSweep";
import { TokenStrip } from "../features/tokens/TokenStrip";
import { type Report, type Run, useReport } from "../shared/data/report";
import { int, ms, pct } from "../shared/format";
import { Empty, ErrorState, Loading } from "../shared/ui/states";
import s from "./App.module.css";

type Split = "heldout" | "dev";

function Hero({ run }: { run: Run }) {
  const rows = run.ladder.gqa?.[run.main_set] ?? [];
  const first = rows[0];
  const last = rows[rows.length - 1];
  if (!first || !last) return null;
  return (
    <section className={s.hero} aria-labelledby="claim">
      <h1 id="claim" className={s.claim}>
        {(first.ms_mean / last.ms_mean).toFixed(1)}× faster decoding, and {pct(last.identical, last.identical === 1 ? 0 : 1)} of transcripts unchanged at batch size 1.
      </h1>
      <p className={s.lede}>
        {ms(first.ms_mean)} per utterance with the plain decoder, {ms(last.ms_mean)} with a KV cache, fused attention and speculative decoding from the CTC head, on{" "}
        {int(run.utterances[run.main_set] ?? 0)} utterances ({run.main_set}).
      </p>
      <ul className={s.gates} aria-label="Gates">
        {run.gates.rows.map((g) => (
          <li key={g.gate} className={s.gate}>
            <span className={g.pass ? s.pass : s.fail}>{g.pass ? "✓ Pass" : "✕ Fail"}</span>
            <span>{g.gate}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Console({ report }: { report: Report }) {
  const [split, setSplit] = useState<Split>(report.heldout ? "heldout" : "dev");
  const run = report[split];
  return (
    <main className={s.page}>
      <header className={s.top}>
        <div>
          <div className={s.title}>ASR decode lab</div>
          <div className={s.sub}>A small speech recogniser for spoken digit strings, and every inference optimisation checked for speed and for identical transcripts.</div>
        </div>
        <div className={s.toggle} role="group" aria-label="Split">
          {(
            [
              ["heldout", "Held-out speaker"],
              ["dev", "Development"],
            ] as const
          ).map(([id, name]) => (
            <button key={id} type="button" aria-pressed={split === id} disabled={!report[id]} onClick={() => setSplit(id)}>
              {name}
            </button>
          ))}
        </div>
      </header>
      {!run ? (
        <Empty title="This split has not run yet">
          Run <code>adl run {split}</code>, then <code>adl report</code>.
        </Empty>
      ) : (
        <>
          <Hero run={run} />
          <section className={s.card} aria-labelledby="speculative">
            <h2 id="speculative" className="sr-only">
              Speculative decoding on real utterances
            </h2>
            <TokenStrip examples={run.examples} />
          </section>
          <section className={s.section} aria-labelledby="ladder">
            <h2 id="ladder">Every decoder at batch size 1</h2>
            <p className={s.note}>GQA model, one CPU thread. Each row adds one optimisation to the row above.</p>
            <Ladder rows={run.ladder.gqa?.[run.main_set] ?? []} />
          </section>
          {run.length_sweep && (
            <section className={s.section} aria-labelledby="sweep">
              <h2 id="sweep">Where a KV cache starts to pay</h2>
              <p className={s.note}>
                A digit string ends after about six tokens, too short for a cache to save anything. The same decoder shape, generating longer outputs, shows where it does.
              </p>
              <div className={s.card}>
                <CacheSweep
                  rows={run.length_sweep}
                  measured={(() => {
                    const r = run.ladder.gqa?.[run.main_set] ?? [];
                    const a = r.find((x) => x.decoder === "recompute");
                    const b = r.find((x) => x.decoder === "kv_cache");
                    return a && b ? a.ms_mean / b.ms_mean : null;
                  })()}
                />
              </div>
            </section>
          )}
          <section className={s.section} aria-labelledby="serving">
            <h2 id="serving">Under load: one at a time against dynamic batching</h2>
            <p className={s.note}>Requests arrive at random; the batcher waits up to 15 ms for up to 16 requests. Compute time is measured, not assumed.</p>
            <div className={s.card}>
              <ServingChart rows={run.serving} />
            </div>
          </section>
          <section className={s.section} aria-labelledby="gqa">
            <h2 id="gqa">Grouped-query attention</h2>
            <div className={s.two}>
              {["mha", "gqa"].map((v) => (
                <div key={v} className={`${s.card} ${s.figure}`}>
                  <div className={s.n}>{pct(run.quality[run.main_set]?.[v] ?? 0, 2)}</div>
                  <div className={s.l}>
                    digit error rate, {v === "mha" ? "4 key/value heads" : "1 shared key/value head"}; {int(run.kv_bytes_per_token[v] ?? 0)} bytes of KV cache per token
                  </div>
                </div>
              ))}
            </div>
          </section>
        </>
      )}
      <p className={s.limits}>
        Real recordings (Free Spoken Digit Dataset, CC BY-SA 4.0), but only six speakers and ten words: error rates on an unseen speaker say more about the data than the architecture. Timing is one CPU
        thread on the machine in the report; no GPU was measured.
      </p>
    </main>
  );
}

export function App() {
  const [load, retry] = useReport();
  if (load.state === "loading")
    return (
      <main className={s.page}>
        <Loading />
      </main>
    );
  if (load.state === "error")
    return (
      <main className={s.page}>
        <ErrorState message={load.message} onRetry={retry} />
      </main>
    );
  return <Console report={load.report} />;
}
