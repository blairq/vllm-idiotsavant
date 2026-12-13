import { clamp, lerp, average } from './math.js';
export function buildSceneConfig() {
  return { width: 800, height: 600, exposure: clamp(1.2, 0.2, 2.0), mid: lerp(0, 100, 0.5), meanHeight: average([10, 20, 30]) };
}
