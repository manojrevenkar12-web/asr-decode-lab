import { useCallback, useEffect, useState } from "react";

export interface LadderRow {
  decoder: string;
  label: string;
  identical: number;
  der: number;
  ms_p50: number;
  ms_p90: number;
  ms_mean: number;
  decoder_ms_mean: number;
  decoder_passes_per_utt: number;
  draft_acceptance: number | null;
}

export interface SweepRow {
  tokens: number;
  recompute_ms: number;
  cache_ms: number;
  speedup: number;
  same_tokens: boolean;
}

export interface ServingRow {
  rate: number;
  policy: string;
  identical: number;
  p50_ms: number;
  p99_ms: number;
  throughput_rps: number;
  mean_batch: number;
}

export interface Gate {
  gate: string;
  value: number;
  limit: string;
  pass: boolean;
}

export interface Example {
  reference: number[];
  heard: number[];
  draft_accepted: number;
  draft_tokens: number;
}

export interface Run {
  split: "dev" | "heldout";
  seeds: number[];
  main_set: string;
  machine: { cpu: string; torch: string; threads: number; python: string };
  utterances: Record<string, number>;
  quality: Record<string, Record<string, number>>;
  ladder: Record<string, Record<string, LadderRow[]>>;
  kv_bytes_per_token: Record<string, number>;
  params: Record<string, number>;
  serving: ServingRow[];
  length_sweep?: SweepRow[];
  examples: Example[];
  training?: { resume_bit_exact: boolean; ddp_max_param_diff: number; param_update_max: number; ddp_tolerance: number; ddp_matches: boolean };
  gates: { rows: Gate[]; pass: boolean };
}

export interface Report {
  dev: Run | null;
  heldout: Run | null;
}

export type Load = { state: "loading" } | { state: "error"; message: string } | { state: "ready"; report: Report };

export function useReport(url = "./data/report.json"): [Load, () => void] {
  const [load, setLoad] = useState<Load>({ state: "loading" });
  const [attempt, setAttempt] = useState(0);
  const retry = useCallback(() => {
    setLoad({ state: "loading" });
    setAttempt((a) => a + 1);
  }, []);
  useEffect(() => {
    let live = true;
    fetch(url)
      .then((r) => {
        if (!r.ok) throw new Error(`${url} answered ${r.status}`);
        return r.json() as Promise<Report>;
      })
      .then((report) => live && setLoad({ state: "ready", report }))
      .catch((e: unknown) => live && setLoad({ state: "error", message: e instanceof Error ? e.message : String(e) }));
    return () => {
      live = false;
    };
  }, [url, attempt]);
  return [load, retry];
}
