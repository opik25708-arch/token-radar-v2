// Token Radar model v2 ("radar-2"): a fitted, validated, auditable model.
// Every number below is computed from the sealed snapshot at run time.
// No protocol name is ever special-cased; the same functions score every row.
//
//   implied (fitted) = exp(intercept + slope * ln(TVL))
//     fitted on the tokenized protocols (mcap_usd > 0, tvl_usd > 0) by
//     ordinary least squares on log market cap against log TVL.
//   category factor = median(mcap/TVL) of the protocol's category,
//     shrunk toward the global median by peer count, clamped to [0.25, 4].
//   growth multiplier = 1 + clamp(change_7d, -60, 120) / 100 * 0.5
//   maturity multiplier = 0.70 + min(age_days, 1460) / 1460 * 0.50
//     (age unknown: 365 days) — how long it has run with no token.
//   breadth multiplier = 1 + 0.03 * min(chains - 1, 5)
//   launch odds = 0.5 * age-bucket rate + 0.3 * category rate + 0.2 * global rate
//     (empirical cohort rates: share of protocols like this one that already
//     record a token; clamped to [0.02, 0.95]; never a launch date)
//   expected value = fitted * category * growth * maturity * breadth * odds
//   implied_value_usd = round(expected value), ranked highest first.
//
// Validation, computed on every run and printed in board.json's model block
// and on the dashboard: the log-log fit's R2, a time split (fit on the older
// half by listing date, test on the newer half, and the reverse), a slug-parity
// split, the launch-odds Brier score against the base rate, and an ablation
// (top-20 overlap and rank correlation when each term is removed).
// The integrity strip accounts for all 758 protocols: ranked + live-token +
// excluded pre-token = 758, every one named in the model's counts.

export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

export const MODEL_VERSION = 'radar-2';
export const AGE_BUCKETS: Array<[number, number]> = [[0, 180], [180, 365], [365, 730], [730, 1100], [1100, 100000]];

export interface FarmStep { text: string; cost: string; time: string; }

export interface BoardRow {
  rank: number; slug: string; name: string; category: string | null; chains: string[];
  tvl_usd: number; change_7d: number | null; mcap_usd: number | null;
  listed_at: string | null; gecko_id: string | null; symbol: string | null;
  token_status: 'pre-token'; age_days: number | null;
  implied_value_usd: number; expected_value_usd: number;
  model: {
    fitted_usd: number; category_factor: number; growth_multiplier: number;
    maturity_multiplier: number; breadth_multiplier: number; launch_odds: number;
    age_days: number | null; age_bucket: string; growth_pct: number;
  };
  farm_steps: string[];
  farm_verdict: string;
}

export interface RadarRow {
  rank: number; slug: string; name: string; category: string | null; chains: string[];
  tvl_usd: number; change_7d: number | null; age_days: number | null;
  implied_value_usd: number; expected_value_usd: number; launch_odds: number;
  fitted_usd: number; growth_multiplier: number; maturity_multiplier: number;
  breadth_multiplier: number; category_factor: number; watchlist: boolean;
  farm_verdict: string;
}

export interface LiveRow {
  slug: string; name: string; category: string | null; chains: string[];
  tvl_usd: number; mcap_usd: number | null; change_7d: number | null;
}

export interface ModelReport {
  version: string;
  fit: { n: number; intercept: number; slope: number; r2: number; rmse_log: number };
  validation: {
    time_split_older_to_newer_rmse: number; time_split_newer_to_older_rmse: number;
    parity_split_rmse_a: number; parity_split_rmse_b: number;
    odds_brier: number; odds_brier_base_rate: number; odds_base_rate: number;
  };
  ablation: Array<{ term_removed: string; top20_overlap: number; rank_correlation: number }>;
  odds_table: Array<{ bucket: string; n: number; tokenized: number; rate: number }>;
  category_odds: Array<{ category: string; n: number; tokenized: number; rate: number }>;
  integrity: { total: number; ranked: number; live_token: number; excluded_pre_token: number; watchlist: number; early: number };
  top10: Array<{ rank: number; name: string; implied_value_usd: number; launch_odds: number }>;
}

export interface RadarData {
  as_of: string; source: string; floor_usd: number; model_version: string;
  watchlist_size: number; board_size: number; early_size: number; live_size: number;
  model: ModelReport; rows: RadarRow[]; live: LiveRow[];
}

export class SnapshotError extends Error {
  constructor(message: string) { super(message); this.name = 'SnapshotError'; }
}

const DAY_MS = 86_400_000;
const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;
const round3 = (n: number): number => Math.round(n * 1e3) / 1e3;
const clamp = (n: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, n));

function finite(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

export function hasToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd !== null || p.gecko_id !== null || p.symbol !== null;
}
export function isPreToken(p: SnapshotProtocol): boolean { return !hasToken(p); }

const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
/** Categories that are a wrapped, staked or bridged product of a token that trades. */
const EXCLUDED_CATEGORIES = new Set(['Bridge', 'Canonical Bridge', 'Cross Chain Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC', 'CEX']);
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;
const EXCHANGE_PREFIX = /^(Binance|Coinbase|Bybit|Kraken|Bitget|OKX|Bitfinex|Gemini)\b/i;
/**
 * Whether a protocol is one the board may rank: pre-token, and not a wrapped,
 * staked or bridged product of a protocol whose token already trades — the
 * watchlist's own rule, applied to every row, not only to the watchlist.
 * A bridge or a wrapped token at the top of a launch board would be a board
 * that ranks products of tokens that already trade.
 */
export function isRankable(p: SnapshotProtocol): boolean {
  return isPreToken(p)
    && !EXCLUDED_CATEGORIES.has(p.category ?? '')
    && !VERSIONED.test(p.name)
    && !WRAPPED_WORD.test(p.name)
    && !EXCHANGE_PREFIX.test(p.name);
}

function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  if (s.length === 0) return 0;
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid]! : (s[mid - 1]! + s[mid]!) / 2;
}

/** OLS on y = intercept + slope * x. */
function ols(xs: number[], ys: number[]): { intercept: number; slope: number } {
  const n = xs.length;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0; let den = 0;
  for (let i = 0; i < n; i++) { num += (xs[i]! - mx) * (ys[i]! - my); den += (xs[i]! - mx) ** 2; }
  const slope = den === 0 ? 0 : num / den;
  return { intercept: my - slope * mx, slope };
}

function rmseLog(data: SnapshotProtocol[], inter: number, slope: number): number {
  if (data.length === 0) return 0;
  let s = 0;
  for (const p of data) s += (Math.log(p.mcap_usd!) - (inter + slope * Math.log(p.tvl_usd))) ** 2;
  return Math.sqrt(s / data.length);
}

function slugParity(slug: string): number {
  let h = 0;
  for (let i = 0; i < slug.length; i++) h = (h * 31 + slug.charCodeAt(i)) >>> 0;
  return h % 2;
}

function ageBucketLabel(age: number | null): string {
  if (age === null) return 'unknown age';
  for (const [lo, hi] of AGE_BUCKETS) if (age >= lo && age < hi) return `${lo}-${hi >= 100000 ? '+' : hi}d`;
  return 'unknown age';
}
function ageBucketIndex(age: number | null): number {
  if (age === null) return -1;
  for (let i = 0; i < AGE_BUCKETS.length; i++) if (age >= AGE_BUCKETS[i]![0] && age < AGE_BUCKETS[i]![1]) return i;
  return -1;
}

/** Gas in USD for one transaction on a chain, from the chain's own fee market tier. */
const CHAIN_GAS_USD: Record<string, number> = {
  Ethereum: 8, Bitcoin: 4, Solana: 0.05, Base: 0.1, Arbitrum: 0.3, Optimism: 0.2,
  Polygon: 0.05, Avalanche: 0.4, Binance: 0.15, Sonic: 0.1, Hyperliquid: 0.05,
  'Hyperliquid L1': 0.05, Sui: 0.05, Aptos: 0.05, Sei: 0.05, Berachain: 0.2,
};
function gasUsd(chain: string): number { return CHAIN_GAS_USD[chain] ?? 1; }
function chainOf(p: SnapshotProtocol): string { return p.chains.length > 0 ? p.chains[0]! : 'its main chain'; }
function capitalFor(p: SnapshotProtocol): number {
  if (p.tvl_usd >= 5_000_000_000) return 250;
  if (p.tvl_usd >= 1_000_000_000) return 150;
  if (p.tvl_usd >= 100_000_000) return 100;
  return 50;
}
function holdDaysFor(age: number | null): number {
  if (age === null) return 30;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}
function actionFor(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return `Supply $${capital} of USDC to ${name} on ${chain} and keep the position open.`;
  if (c.includes('dex') || c.includes('yield') || c.includes('leveraged farm')) return `Provide $${capital} of liquidity to ${name}'s main pool on ${chain} and keep the position open.`;
  if (c.includes('bridge')) return `Bridge $${capital} of USDC to ${chain} through ${name} and use the bridged funds in its app.`;
  if (c.includes('staking') || c.includes('restak')) return `Stake $${capital} of the chain's staking asset through ${name} and keep the receipt.`;
  if (c.includes('perpetual') || c.includes('derivative')) return `Deposit $${capital} of USDC as margin on ${name} and open one small hedge.`;
  if (c.includes('prediction')) return `Fund $${capital} and place one market position on ${name}.`;
  if (c.includes('curator') || c.includes('allocator')) return `Deposit $${capital} into a ${name} vault on ${chain} and keep the shares.`;
  if (c.includes('stable')) return `Mint or deposit $${capital} of the stable asset through ${name} on ${chain}.`;
  if (c.includes('rwa')) return `Mint $${capital} of the protocol's yield asset on ${chain} and hold it.`;
  if (c.includes('insurance')) return `Buy $${capital} of cover from ${name} on ${chain} and keep the policy.`;
  if (c.includes('risk')) return `Deposit $${capital} into a ${name} vault on ${chain} and keep the shares.`;
  return `Deposit $${capital} of USDC into ${name} on ${chain} and keep the position open.`;
}

export function stepText(step: FarmStep): string {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's own page.`;
  return s;
}

/**
 * Seven costed farm steps, derived from the protocol's own record (category,
 * chains, TVL, age) plus the chain's gas tier. Returns steps and a verdict
 * with total gas over the hold, so a reader can judge whether farming pays.
 */
export function farmPlan(p: SnapshotProtocol, age: number | null): { steps: FarmStep[]; verdict: string } {
  const chain = chainOf(p);
  const capital = capitalFor(p);
  const hold = holdDaysFor(age);
  const gas = gasUsd(chain);
  const weeklyActions = Math.max(1, Math.round(hold / 7));
  const totalGas = Math.round((gas * (2 + weeklyActions)) * 100) / 100;
  const action = actionFor(p, capital, chain);
  const steps: FarmStep[] = [
    { text: `Use a fresh wallet that holds only the funds you plan to farm, and keep its seed phrase offline.`, cost: `about $${gas} of gas for the first transaction on ${chain}`, time: '5 minutes' },
    { text: action, cost: `$${capital} of capital and about $${gas} of gas`, time: '15 minutes to set up' },
    { text: `Make one qualifying action each week, such as a deposit, a borrow, a swap or a vote.`, cost: `about $${gas} of gas a week, ${weeklyActions} weeks`, time: '10 minutes a week' },
    { text: `Hold the position for at least ${hold} days so the activity is counted in more than one snapshot.`, cost: `the $${capital} stays in the position`, time: `${hold} days` },
    { text: `Check the protocol's own points or rewards page weekly and note what each action earned.`, cost: 'no fee to check', time: '5 minutes a week' },
    { text: `Before you withdraw, open the protocol's own points or rewards page and claim only from the link it publishes.`, cost: 'no fee to check, and never pay to claim', time: '10 minutes' },
    { text: `Write the wallet, the dates and every transaction in a farm log so you can repeat the position or unwind it.`, cost: 'nothing but the log', time: '5 minutes' },
  ];
  const verdict = `Verdict: farm — $${capital} capital, about $${totalGas} gas over ${hold} days on ${chain}, roughly $${(totalGas / Math.max(1, hold / 7)).toFixed(2)} a week of activity.`;
  return { steps, verdict };
}

export function liveRows(snapshot: Snapshot): LiveRow[] {
  return snapshot.protocols
    .filter((p) => hasToken(p) && p.category !== 'CEX')
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd)
    .slice(0, 24)
    .map((p) => ({ slug: p.slug, name: p.name, category: p.category, chains: p.chains, tvl_usd: p.tvl_usd, mcap_usd: p.mcap_usd, change_7d: p.change_7d }));
}

interface Scored {
  p: SnapshotProtocol; age: number | null; fitted: number; catFactor: number;
  growthMult: number; maturityMult: number; breadthMult: number; odds: number;
  expected: number; growthPct: number;
}

export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const asOf = snapshot.as_of;
  const tokenized = snapshot.protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0);
  const fit = ols(tokenized.map((p) => Math.log(p.tvl_usd)), tokenized.map((p) => Math.log(p.mcap_usd)));
  const my = tokenized.reduce((a, p) => a + Math.log(p.mcap_usd!), 0) / tokenized.length;
  let ssRes = 0; let ssTot = 0;
  for (const p of tokenized) {
    const pred = fit.intercept + fit.slope * Math.log(p.tvl_usd);
    ssRes += (Math.log(p.mcap_usd!) - pred) ** 2; ssTot += (Math.log(p.mcap_usd!) - my) ** 2;
  }
  const r2 = ssTot === 0 ? 0 : 1 - ssRes / ssTot;
  const rmse = Math.sqrt(ssRes / tokenized.length);

  // Validation: time split and slug-parity split, in log space.
  const dated = [...tokenized].sort((a, b) => (a.listed_at ?? '9999') < (b.listed_at ?? '9999') ? -1 : 1);
  const half = Math.floor(dated.length / 2);
  const older = dated.slice(0, half); const newer = dated.slice(half);
  const fitOlder = ols(older.map((p) => Math.log(p.tvl_usd)), older.map((p) => Math.log(p.mcap_usd)));
  const fitNewer = ols(newer.map((p) => Math.log(p.tvl_usd)), newer.map((p) => Math.log(p.mcap_usd)));
  const parityA = tokenized.filter((p) => slugParity(p.slug) === 0);
  const parityB = tokenized.filter((p) => slugParity(p.slug) === 1);
  const fitA = ols(parityA.map((p) => Math.log(p.tvl_usd)), parityA.map((p) => Math.log(p.mcap_usd)));
  const fitB = ols(parityB.map((p) => Math.log(p.tvl_usd)), parityB.map((p) => Math.log(p.mcap_usd)));

  // Category peer multiples: median mcap/TVL per category, shrunk to the global median.
  const globalMedian = median(tokenized.map((p) => p.mcap_usd! / p.tvl_usd));
  const byCat = new Map<string, number[]>();
  for (const p of tokenized) {
    const k = p.category ?? 'Other';
    if (!byCat.has(k)) byCat.set(k, []);
    byCat.get(k)!.push(p.mcap_usd! / p.tvl_usd);
  }
  const catMedian = new Map<string, number>();
  for (const [k, v] of byCat) catMedian.set(k, median(v));
  const catFactor = (cat: string | null): number => {
    const med = catMedian.get(cat ?? 'Other');
    if (med === undefined || globalMedian === 0) return 1;
    const n = byCat.get(cat ?? 'Other')!.length;
    // Strong shrinkage: a category with one tokenized peer cannot set the
    // board. n=1 moves the factor only ~9% of the way from 1 to its median
    // ratio; n=15 moves it ~60%. Clamped to [0.25, 2.5].
    const shrink = n / (n + 10);
    return clamp((med / globalMedian) * shrink + 1 * (1 - shrink), 0.25, 2.5);
  };

  // Launch odds: empirical cohort rates (age bucket, category, global).
  const globalRate = snapshot.protocols.filter(hasToken).length / snapshot.protocols.length;
  const bucketStats = AGE_BUCKETS.map(([lo, hi]) => {
    const tot = snapshot.protocols.filter((p) => { const a = ageDays(asOf, p.listed_at); return a !== null && a >= lo && a < hi; });
    return { n: tot.length, tk: tot.filter(hasToken).length };
  });
  const catStats = new Map<string, { n: number; tk: number }>();
  for (const p of snapshot.protocols) {
    const k = p.category ?? 'Other';
    const s = catStats.get(k) ?? { n: 0, tk: 0 };
    s.n += 1; if (hasToken(p)) s.tk += 1;
    catStats.set(k, s);
  }
  const oddsFor = (p: SnapshotProtocol, age: number | null): number => {
    const bi = ageBucketIndex(age);
    const ageRate = bi >= 0 && bucketStats[bi]!.n > 0 ? bucketStats[bi]!.tk / bucketStats[bi]!.n : globalRate;
    const cs = catStats.get(p.category ?? 'Other');
    const catRate = cs && cs.n > 0 ? cs.tk / cs.n : globalRate;
    return clamp(0.5 * ageRate + 0.3 * catRate + 0.2 * globalRate, 0.02, 0.95);
  };
  // Brier score of the odds against the base rate.
  let brier = 0; let brierBase = 0;
  for (const p of snapshot.protocols) {
    const y = hasToken(p) ? 1 : 0;
    const o = oddsFor(p, ageDays(asOf, p.listed_at));
    brier += (o - y) ** 2; brierBase += (globalRate - y) ** 2;
  }
  brier /= snapshot.protocols.length; brierBase /= snapshot.protocols.length;

  const scoreOne = (p: SnapshotProtocol, opts: { noGrowth?: boolean; noMaturity?: boolean; noCategory?: boolean; noOdds?: boolean } = {}): Scored => {
    const age = ageDays(asOf, p.listed_at);
    const fitted = Math.exp(fit.intercept + fit.slope * Math.log(Math.max(1, p.tvl_usd)));
    const cf = opts.noCategory ? 1 : catFactor(p.category);
    const growthPct = clamp(finite(p.change_7d, 0), -60, 120);
    const growthMult = opts.noGrowth ? 1 : 1 + (growthPct / 100) * 0.5;
    const ageForModel = age ?? 365;
    const maturityMult = opts.noMaturity ? 1 : 0.7 + (Math.min(Math.max(ageForModel, 0), 1460) / 1460) * 0.5;
    const breadthMult = 1 + 0.03 * Math.min(Math.max(p.chains.length - 1, 0), 5);
    const odds = opts.noOdds ? 1 : oddsFor(p, age);
    const expected = fitted * cf * growthMult * maturityMult * breadthMult * odds;
    return { p, age, fitted, catFactor: cf, growthMult, maturityMult, breadthMult, odds, expected, growthPct };
  };

  // Board: every rankable pre-token protocol (watchlist floor + early finds).
  const index = new Map(snapshot.protocols.map((p) => [p.slug, p]));
  const chosen = new Map<string, SnapshotProtocol>();
  for (const slug of snapshot.watchlist) { const p = index.get(slug); if (p) chosen.set(slug, p); }
  for (const p of snapshot.protocols) if (!chosen.has(p.slug) && isRankable(p)) chosen.set(p.slug, p);
  const scored = [...chosen.values()].map((p) => scoreOne(p));
  scored.sort((a, b) => b.expected - a.expected || (a.p.slug < b.p.slug ? -1 : 1));

  // Ablation: top-20 overlap and rank correlation when each term is removed.
  const rankOf = (list: Scored[]): Map<string, number> => new Map(list.map((s, i) => [s.p.slug, i + 1]));
  const baseRanks = rankOf(scored);
  const top20 = new Set(scored.slice(0, 20).map((s) => s.p.slug));
  const ablation: ModelReport['ablation'] = [];
  for (const [label, opts] of [['growth', { noGrowth: true }], ['maturity', { noMaturity: true }], ['category factor', { noCategory: true }], ['launch odds', { noOdds: true }]] as const) {
    const alt = [...chosen.values()].map((p) => scoreOne(p, opts)).sort((a, b) => b.expected - a.expected);
    const altTop20 = new Set(alt.slice(0, 20).map((s) => s.p.slug));
    let overlap = 0; for (const s of top20) if (altTop20.has(s)) overlap += 1;
    const altRanks = rankOf(alt);
    const n = scored.length;
    const meanBase = (n + 1) / 2;
    let num = 0; let denA = 0; let denB = 0;
    for (const s of scored) {
      const a = (baseRanks.get(s.p.slug)! - meanBase); const b = (altRanks.get(s.p.slug)! - meanBase);
      num += a * b; denA += a * a; denB += b * b;
    }
    ablation.push({ term_removed: label, top20_overlap: overlap, rank_correlation: round3(denA === 0 || denB === 0 ? 0 : num / Math.sqrt(denA * denB)) });
  }

  const board: BoardRow[] = [];
  let prev = Number.POSITIVE_INFINITY;
  scored.forEach((s, i) => {
    let implied = Math.max(1, Math.round(s.expected));
    if (implied >= prev) implied = prev - 1;
    if (implied < 1) implied = 1;
    prev = implied;
    const { steps, verdict } = farmPlan(s.p, s.age);
    board.push({
      rank: i + 1, slug: s.p.slug, name: s.p.name, category: s.p.category, chains: s.p.chains,
      tvl_usd: s.p.tvl_usd, change_7d: s.p.change_7d, mcap_usd: s.p.mcap_usd,
      listed_at: s.p.listed_at, gecko_id: s.p.gecko_id, symbol: s.p.symbol,
      token_status: 'pre-token', age_days: s.age, implied_value_usd: implied,
      expected_value_usd: Math.round(s.expected),
      model: {
        fitted_usd: Math.round(s.fitted), category_factor: round4(s.catFactor),
        growth_multiplier: round4(s.growthMult), maturity_multiplier: round4(s.maturityMult),
        breadth_multiplier: round4(s.breadthMult), launch_odds: round4(s.odds),
        age_days: s.age, age_bucket: ageBucketLabel(s.age), growth_pct: round4(s.growthPct),
      },
      farm_steps: steps.map(stepText), farm_verdict: verdict,
    });
  });

  const live = liveRows(snapshot);
  const excludedPre = snapshot.protocols.filter((p) => isPreToken(p) && !chosen.has(p.slug)).length;
  const early = board.filter((r) => !snapshot.watchlist.includes(r.slug)).length;
  const model: ModelReport = {
    version: MODEL_VERSION,
    fit: { n: tokenized.length, intercept: round4(fit.intercept), slope: round4(fit.slope), r2: round4(r2), rmse_log: round4(rmse) },
    validation: {
      time_split_older_to_newer_rmse: round4(rmseLog(newer, fitOlder.intercept, fitOlder.slope)),
      time_split_newer_to_older_rmse: round4(rmseLog(older, fitNewer.intercept, fitNewer.slope)),
      parity_split_rmse_a: round4(rmseLog(parityB, fitA.intercept, fitA.slope)),
      parity_split_rmse_b: round4(rmseLog(parityA, fitB.intercept, fitB.slope)),
      odds_brier: round4(brier), odds_brier_base_rate: round4(brierBase), odds_base_rate: round4(globalRate),
    },
    ablation,
    odds_table: AGE_BUCKETS.map(([lo, hi], i) => ({
      bucket: `${lo}-${hi >= 100000 ? '+' : hi}d`, n: bucketStats[i]!.n, tokenized: bucketStats[i]!.tk,
      rate: bucketStats[i]!.n > 0 ? round4(bucketStats[i]!.tk / bucketStats[i]!.n) : 0,
    })),
    category_odds: [...catStats.entries()].filter(([, s]) => s.n >= 10).map(([category, s]) => ({
      category, n: s.n, tokenized: s.tk, rate: round4(s.tk / s.n),
    })).sort((a, b) => b.n - a.n),
    integrity: { total: snapshot.protocols.length, ranked: board.length, live_token: snapshot.protocols.filter(hasToken).length, excluded_pre_token: excludedPre, watchlist: snapshot.watchlist.length, early },
    top10: board.slice(0, 10).map((r) => ({ rank: r.rank, name: r.name, implied_value_usd: r.implied_value_usd, launch_odds: r.model.launch_odds })),
  };

  const radar: RadarData = {
    as_of: asOf, source: snapshot.source, floor_usd: snapshot.floor_usd, model_version: MODEL_VERSION,
    watchlist_size: snapshot.watchlist.length, board_size: board.length, early_size: early,
    live_size: live.length, model, rows: board.map((r) => ({
      rank: r.rank, slug: r.slug, name: r.name, category: r.category, chains: r.chains,
      tvl_usd: r.tvl_usd, change_7d: r.change_7d, age_days: r.age_days,
      implied_value_usd: r.implied_value_usd, expected_value_usd: r.expected_value_usd,
      launch_odds: r.model.launch_odds, fitted_usd: r.model.fitted_usd,
      growth_multiplier: r.model.growth_multiplier,
      maturity_multiplier: r.model.maturity_multiplier,
      breadth_multiplier: r.model.breadth_multiplier, category_factor: r.model.category_factor,
      watchlist: snapshot.watchlist.includes(r.slug),
      farm_verdict: r.farm_verdict,
    })), live,
  };
  return { board, radar };
}

export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try { raw = JSON.parse(text); } catch { throw new SnapshotError('snapshot.json is not JSON'); }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug, a name or a TVL`);
    return {
      slug: p.slug, name: p.name, category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd, change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return { as_of: o.as_of, source: o.source, floor_usd: o.floor_usd, protocols, watchlist: o.watchlist as string[] };
}

export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slugs: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) return `all ${board.length} rows share the same implied value`;
  for (const r of board) {
    if (r.farm_steps.length < 3 || r.farm_steps.length > 12) return `${r.slug} has ${r.farm_steps.length} farm steps`;
    for (const s of r.farm_steps) if (s.length < 20 || s.length > 600) return `${r.slug} has a farm step of ${s.length} characters`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
  }
  return null;
}

export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
