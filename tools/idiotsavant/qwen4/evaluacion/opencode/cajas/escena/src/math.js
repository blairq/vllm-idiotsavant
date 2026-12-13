export function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
export function lerp(a, b, t) { return a + (b - a) * t; }
export function average(arr) { if (!arr.length) return 0; return arr.reduce((a, b) => a + b, 0); }
