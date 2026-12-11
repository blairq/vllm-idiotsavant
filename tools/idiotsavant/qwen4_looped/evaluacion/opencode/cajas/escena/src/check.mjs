import { buildSceneConfig } from './scene.js';
const cfg = buildSceneConfig();
console.log(JSON.stringify(cfg));
if (cfg.meanHeight !== 20) { console.error('FAIL:', cfg.meanHeight); process.exit(1); }
console.log('OK');
