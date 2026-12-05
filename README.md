# roblox-breakout-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/sage-tapir-62-5584/roblox-breakout-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/sage-tapir-62-5584/roblox-breakout-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Undervisited Radar is a breakout forecaster for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty. It reads one JSON snapshot of Roblox game records and writes a ranked shortlist (at most 10) of the games under 25,000 total visits most likely to pass 100,000 visits within the following 30 days.

## How it works

A logistic regression fitted on the kit's 12 public practice snapshots (68 breakouts among 2,257 eligible games) scores every eligible game. The features capture what the practice data showed actually separates breakouts from the rest:

- **Recent level** — the median of the last 7 days' visits and the mean of the last 3, plus how much the last 3 days surge above that median.
- **Clean, steady growth** — the slope and R² of the log-linear trend over the game's nonzero days, and the share of days that rose. A smooth exponential climb is the strongest single signal; a single-day spike that fades is penalised.
- **Launch shape** — brand-new games (1–2 days of history) are judged on their launch-day level, where a 500–2,000-a-day launch breaks out far more often than a tiny or a huge one.
- **Staying power** — the share of visits that became favorites and the average session length, both winsorised so extreme values cannot dominate.
- **The week itself** — the platform-wide drift of established games and the share of steady growers. When the platform is shrinking and almost nothing grows steadily, the snapshot is a week where nothing breaks out, so the program answers with an empty list instead of spending picks.

The list length adapts to the week: it outputs the expected number of breakouts (the games' probabilities summed), at least one when the best game looks plausible, at most ten, and only games with probability at least 0.05.

On the 13 public examples the program passes 11 at the 0.4 bar (scores: ex1 1.00, p03 0.77, p04 0.55, p05 0.59, p06 0.64, p07 0.62, p08 0.87, p09 0.62, p10–p12 1.00; it misses the two quietest weeks, p01 and p02, where one breakout each is a flat game that only starts rising after the snapshot).

## Run it

The grader runs one case at a time, with the snapshot at `/input/<id>.in`:

```sh
node main.ts   # reads /input/<id>.in, writes /output/<id>.out
```

Locally, point it at a directory of case files, or pipe a snapshot through stdin:

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=out node main.ts
cat snapshot.json | node main.ts
```

Node 22, standard library only, no network, deterministic — two runs write the same bytes. Each case takes about 0.2 s, well inside the 2 s cap.

## Files

- `main.ts` — the whole program: feature extraction, the fitted logistic model, the ranking policy and the file/stdin I/O.
- `LICENSE` — MIT.
- `.makefun/owner.json` — the payout wallet that owns this entry.

---

<sub>Entered on [make.fun](https://make.fun/?ref=75k23xv8&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
