export const pct = (x: number, d = 1) => `${(100 * x).toFixed(d)}%`;
export const ms = (x: number) => `${x < 10 ? x.toFixed(1) : Math.round(x)}\u00a0ms`;
export const int = (x: number) => Math.round(x).toLocaleString("en");
