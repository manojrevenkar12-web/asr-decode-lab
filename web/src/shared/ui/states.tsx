import type { ReactNode } from "react";
import s from "./states.module.css";

export function Loading() {
  return (
    <div className={s.skeleton} role="status" aria-label="Loading the report">
      {[60, 100, 90, 70].map((w) => (
        <div key={w} className={s.bar} style={{ width: `${w}%` }} />
      ))}
    </div>
  );
}

export function ErrorState({ message, onRetry }: { message: string; onRetry: () => void }) {
  return (
    <div className={s.state} role="alert">
      <h2>The report did not load</h2>
      <p>
        {message}. Run <code>adl run dev</code> and <code>adl report</code>; the console reads <code>web/public/data/report.json</code>.
      </p>
      <button type="button" className={s.retry} onClick={onRetry}>
        Try again
      </button>
    </div>
  );
}

export function Empty({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className={s.state}>
      <h2>{title}</h2>
      <p>{children}</p>
    </div>
  );
}
