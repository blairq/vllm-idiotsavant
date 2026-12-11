const fs = require('fs');
const NL = String.fromCharCode(10);
const SQ = String.fromCharCode(39);

const header = [
  '/**',
  ' * Static item catalog for the loop-stress sandbox economy tests.',
  ' * Provides a fixed roster of purchasable goods so scene builders and balance',
  ' * loops can iterate over stable data without randomness or I/O at runtime.',
  ' */',
].join(NL);

const tierTypedef = [
  '',
  "/** Rarity band for a catalog entry; higher tiers occupy disjoint cost ranges.",
  " * @typedef {'common'|'uncommon'|'rare'|'epic'|'legendary'} Tier",
  ' */',
].join(NL);

const itemTypedef = [
  '',
  '/** One purchasable catalog entry.',
  ' * @typedef {Object} CatalogItem',
  ' * @property {number} id - Unique identifier; consecutive from \n\n\n\n\n{\n *\n}\n.',
  ' * @property {string} name - Display name shown in shops and logs.',
  ' * @property {Tier} tier - Rarity band governing price bracket.',
  ' * @property {number} cost - Price in gold pieces; strictly increasing within each tier.',
  ' * @property {string} description - Short flavor/mechanics blurb.',
  ' */',
].join(NL);

const docItems = [
  '',
  '/**',
  ' * Canonical item roster consumed by downstream scene/config builders.',
  ' *',
  ' * Exactly twenty entries spanning five tiers of four items each,',
  ' * ordered by ascending tier then descending cost within each tier.',
  ' * Consumers may rely on:',
  ' * - unique ids equal to their one-based position (1..20),',
  ' * - strictly increasing costs within every tier,',
  ' * - disjoint cost ranges across tiers.',
  ' *',
  ' * Treat as frozen data: derive copies instead of mutating in place so',
  ' * parallel loop iterations never observe half-applied edits.',
  ' *',
  ' * @type {CatalogItem[]}',
  ' */',
].join(NL);

// Rows use | separators to avoid quote nesting issues; fields: id|name|tier|cost|description. \n\n\n\n\n{\n *\n}\n. \n\n\n\n\n{\n *\n}\n. \n\n\n\n\n{\n *\n}\n. \n\n\n\n\n{\n *\n}\n. \n\n\n\n\n{\n *\n}\n. \n\n\n\n\n{\n *\n}\n. \n\n\n\n\n{\n *\n}\n. \n\n\n\n\n{\n *\n}\n. \n\n\n\n\n{\n *\n}\n. \n\n\n\n\n{\n *\n}\n. \n\n
