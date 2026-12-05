// Undervisited Radar: rank the Roblox games under 25,000 visits most likely to
// pass 100,000 visits within 30 days of the snapshot.
//
// The entry reads one snapshot per run from /input/<id>.in (or, when no such
// file exists, from stdin) and writes {"ranked": [...]} to /output/<id>.out
// (or stdout). At most 10 ids, each an eligible game of this snapshot.
//
// Model: a logistic regression fitted on the kit's 12 public practice
// snapshots (68 breakouts, 2,257 eligible non-breakouts). Its features
// describe each game's recent level, how cleanly and steadily its daily
// visits grow, whether the growth is a one-day spike, how new the game is,
// and how strong the whole platform looks that week. The fitted weights,
// standardisation constants and intercept are the W, MU, SD and B below.
//
// Ranking policy: score every eligible game, then output the top k, where k
// is the expected number of breakouts (the probabilities summed, rounded
// half-to-even), at least one when the best game looks plausible, at most
// ten, and only games with probability >= 0.05. When the platform itself is
// shrinking (established games' daily visits falling and the platform total
// flat) the snapshot is a week where nothing breaks out, so output [].
//
// Nothing here is random, reads no network and writes the same bytes on
// every run.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";

// Logistic regression fitted on the 12 public practice snapshots.
// Feature order: logLevel, s_pos, s_neg, mono_nz, logCov, favr, sess,
// logAge, logSpike, logR3, wk, logNd, nd1, nd2, r2_pos, r2*s_pos,
// launch_good, launch_logLevel, logM3, logSurge, est_slope, plat_ratio,
// steady_frac.
const W = [0.504418, 0.002909, -0.15944, 0.325907, 0.514964, 0.593028, 0.358212, 0.034198, -1.149281, 0.301596, 0.7244, 0.332062, 0.435209, -0.390585, -0.248867, 0.529614, 0.23018, -0.032613, 0.574504, 0.242497, -0.047731, -0.207701, 0.388555];
const MU = [4.649789, 0.042084, -0.025973, 0.513621, 0.111857, 0.050798, 1.371621, 3.572307, 1.081041, 0.760162, -0.001038, 2.353119, 0.022356, 0.033964, 0.197715, 0.022731, 0.023646, 0.84092, 4.713145, 0.064139, 0.008037, 1.352295, 0.137145];
const SD = [1.491428, 0.072101, 0.051798, 0.185633, 0.194494, 0.025646, 0.725152, 1.581564, 0.528143, 0.401355, 0.018467, 0.621904, 0.147838, 0.181136, 0.302569, 0.048286, 0.151943, 2.090387, 1.546411, 0.53886, 0.018639, 0.341271, 0.084725];
const B = -5.746188;

const TOP_MIN_P = 0.15; // best game must clear this for a non-empty list
const PICK_MIN_P = 0.05; // a pick must clear this
const MAX_PICKS = 10;

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
const log1p = (v: number): number => Math.log1p(v);

/** Round half-to-even, as the reference fit does. */
function roundHalfEven(v: number): number {
  const f = Math.floor(v);
  const d = v - f;
  if (d < 0.5) return f;
  if (d > 0.5) return f + 1;
  return f % 2 === 0 ? f : f + 1;
}

function median(vals: number[]): number {
  if (vals.length === 0) return 0;
  const s = [...vals].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? (s[m] as number) : ((s[m - 1] as number) + (s[m] as number)) / 2;
}

/** Least-squares slope of log(v + 1) against the day index. */
function slopeLog(vals: number[]): number {
  const n = vals.length;
  if (n === 0) return 0;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += i;
    my += Math.log(vals[i] + 1);
  }
  mx /= n;
  my /= n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const dx = i - mx;
    num += dx * (Math.log(vals[i] + 1) - my);
    den += dx * dx;
  }
  return den === 0 ? 0 : num / den;
}

/** R^2 of the log-linear fit, with the slope. */
function r2Slope(vals: number[]): { r2: number; slope: number } {
  const n = vals.length;
  if (n === 0) return { r2: 0, slope: 0 };
  const slope = slopeLog(vals);
  let my = 0;
  for (const v of vals) my += Math.log(v + 1);
  my /= n;
  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < n; i++) {
    const y = Math.log(vals[i] + 1);
    const pred = my + slope * (i - (n - 1) / 2);
    ssRes += (y - pred) * (y - pred);
    ssTot += (y - my) * (y - my);
  }
  return { r2: 1 - ssRes / Math.max(ssTot, 1e-9), slope };
}

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Scored {
  id: string;
  p: number;
  idx: number;
}

function rank(snapshot: { games: Game[] }): string[] {
  const games = snapshot.games ?? [];
  const nDays = games.length > 0 ? games[0].daily_visits.length : 0;

  // Week context from the established games (25,000 visits or more).
  const established = games.filter((g) => g.visits >= 25000);
  const wk = established.length > 0 ? median(established.map((g) => slopeLog(g.daily_visits))) : 0;
  const totE: number[] = [];
  const tot: number[] = [];
  for (let i = 0; i < nDays; i++) {
    let se = 0;
    let st = 0;
    for (const g of established) se += g.daily_visits[i] ?? 0;
    for (const g of games) st += g.daily_visits[i] ?? 0;
    totE.push(se);
    tot.push(st);
  }
  const estSlope = slopeLog(totE);
  const first3 = tot.slice(0, 3).reduce((a, b) => a + b, 0);
  const last3 = tot.slice(-3).reduce((a, b) => a + b, 0);
  const platRatio = last3 / Math.max(first3, 1);

  // A week where nothing breaks out: the platform is shrinking and almost
  // nothing grows steadily. Answer empty rather than spend picks.
  if (estSlope < -0.008 && platRatio < 1.1) return [];

  const eligible = games.filter((g) => g.visits < 25000);

  // Steady growers among the eligible games, as a share of them.
  const steady = (g: Game): boolean => {
    const nz = g.daily_visits.filter((v) => v > 0);
    if (nz.length < 7) return false;
    const s = slopeLog(nz);
    let up = 0;
    for (let i = 0; i + 1 < nz.length; i++) if ((nz[i + 1] as number) >= (nz[i] as number)) up++;
    const mono = nz.length > 1 ? up / (nz.length - 1) : 0.5;
    return s >= 0.05 && s <= 0.25 && mono >= 0.5;
  };
  const steadyFrac = eligible.length > 0 ? eligible.filter(steady).length / eligible.length : 0;

  const scored: Scored[] = [];
  eligible.forEach((g, idx) => {
    const d = g.daily_visits;
    const nz = d.filter((v) => v > 0);
    const nd = nz.length;
    const last7 = d.slice(-7);
    const m3 = d.slice(-3).reduce((a, b) => a + b, 0) / 3;
    const med7 = median(last7);
    const level = nd >= 7 ? med7 : nd > 0 ? nz.reduce((a, b) => a + b, 0) / nd : 0;
    let sNz = 0;
    let r2Nz = 0;
    if (nd >= 3) {
      const r = r2Slope(nz);
      sNz = r.slope;
      r2Nz = r.r2;
    } else if (nd === 2) {
      sNz = Math.log(((nz[1] as number) + 1) / ((nz[0] as number) + 1));
    }
    let up = 0;
    for (let i = 0; i + 1 < nz.length; i++) if ((nz[i + 1] as number) >= (nz[i] as number)) up++;
    const monoNz = nz.length > 1 ? up / (nz.length - 1) : 0.5;
    const spike = Math.max(...d) / Math.max(level, 1);
    let r3: number;
    if (nd >= 6) {
      const recent = nz.slice(-3).reduce((a, b) => a + b, 0) / 3;
      const prior = nz.slice(-7, -3).reduce((a, b) => a + b, 0) / 4;
      r3 = recent / Math.max(prior, 1);
    } else if (nd >= 2) {
      r3 = (nz[nd - 1] as number) / Math.max(nz[0] as number, 1);
    } else {
      r3 = 1;
    }
    const need = 100000 - g.visits;
    const sEff = clamp(sNz, -0.05, 0.12);
    let proj = 0;
    if (level > 0) {
      let sum = 0;
      for (let t = 1; t <= 30; t++) sum += Math.exp(sEff * t) * Math.pow(0.97, t);
      proj = level * sum;
    }
    const cov = proj / Math.max(need, 1);
    const favr = Math.min(g.favorites / Math.max(g.visits, 1), 0.1);
    const sess = Math.min(g.avg_session_min, 30);
    const launchGood = nd <= 2 && level >= 400 && level < 2200 ? 1 : 0;
    const surge = m3 / Math.max(level, 1);

    const x = [
      log1p(level),
      Math.max(sNz, 0),
      Math.min(sNz, 0),
      monoNz,
      log1p(cov),
      favr,
      sess / 10,
      Math.log(Math.max(g.days_since_release, 1)),
      log1p(spike),
      log1p(r3),
      wk,
      Math.log(Math.max(nd, 1)),
      nd === 1 ? 1 : 0,
      nd === 2 ? 1 : 0,
      sNz > 0 ? r2Nz : 0,
      r2Nz * Math.max(sNz, 0),
      launchGood,
      nd <= 5 ? log1p(level) : 0,
      log1p(m3),
      Math.log(Math.max(surge, 0.01)),
      estSlope,
      platRatio,
      steadyFrac,
    ];
    let z = B;
    for (let j = 0; j < x.length; j++) {
      z += (((x[j] as number) - (MU[j] as number)) / (SD[j] as number)) * (W[j] as number);
    }
    const zc = clamp(z, -30, 30);
    const p = 1 / (1 + Math.exp(-zc));
    scored.push({ id: g.id, p, idx });
  });

  scored.sort((a, b) => (b.p - a.p) || (a.idx - b.idx));
  if (scored.length === 0) return [];
  const totalP = scored.reduce((a, s) => a + s.p, 0);
  let k = roundHalfEven(totalP);
  if ((scored[0] as Scored).p >= TOP_MIN_P) k = Math.max(1, k);
  k = clamp(k, 0, MAX_PICKS);
  return scored.filter((s) => s.p >= PICK_MIN_P).slice(0, k).map((s) => s.id);
}

function processText(text: string): string {
  const snapshot = JSON.parse(text) as { games: Game[] };
  return `${JSON.stringify({ ranked: rank(snapshot) })}\n`;
}

function main(): void {
  let files: string[] = [];
  try {
    files = readdirSync(INPUT_DIR).filter((f) => f.endsWith(".in")).sort();
  } catch {
    files = [];
  }
  if (files.length > 0) {
    mkdirSync(OUTPUT_DIR, { recursive: true });
    for (const file of files) {
      const text = readFileSync(join(INPUT_DIR, file), "utf8");
      const out = processText(text);
      writeFileSync(join(OUTPUT_DIR, `${file.slice(0, -3)}.out`), out);
    }
    return;
  }
  // No case file: read the snapshot from stdin, write the answer to stdout.
  let text = "";
  process.stdin.setEncoding("utf8");
  process.stdin.on("data", (chunk: string) => {
    text += chunk;
  });
  process.stdin.on("end", () => {
    process.stdout.write(text.trim().length > 0 ? processText(text) : '{"ranked":[]}\n');
  });
}

main();
