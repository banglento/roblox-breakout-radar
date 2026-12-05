[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/banglento/roblox-breakout-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/banglento/roblox-breakout-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Roblox Breakout Radar

A small forecaster that reads one snapshot of Roblox games and ranks the
under-25k-visit titles most likely to pass 100,000 visits within the next
30 days. One file, stdlib-only Python, no network, deterministic.

## The idea

A breakout needs a big, sustained lift — not a big day. So instead of
ranking by who's hot right now, this looks at *how* a game has been
growing over the last two weeks:

- **Steady exponential growth beats a spike.** A log-linear fit over the
  14 daily counts gives a growth slope and an R². The games that break
  out are the ones whose slope is high *and* steady. A single huge day
  that fades the next morning scores low even when the last-3-days
  average looks impressive — those are the traps.
- **Level has to be enough.** The fitted level at the snapshot is
  checked against the gap to 100k: a game doing 200 visits a day
  basically never closes a 90k gap in a month, however fast it grows.
- **Staying power matters.** Favourites per visit and session length
  are noisy, but in the practice data the steady growers with high
  favourites and long sessions kept growing about twice as often as the
  ones without. They nudge the score up.
- **New launches get their own treatment.** A game with only a few days
  of history has no reliable slope, so it is judged on its level and its
  trend over the days it actually has — and a launch already fading
  day over day is treated as fading, not growing.

Then two week-level rules, because quiet weeks and viral weeks are
completely different games:

- **Short list in a quiet week.** The model adds up its probabilities
  to guess how many breakouts the week holds, and lists about 0.6×
  that many games (max 10). Listing ten names in a week with two real
  breakouts just buries them in the denominator.
- **Empty list when nothing is brewing.** If the snapshot holds no
  strong steady grower at all (a week of history, R² ≥ 0.75, slope
  ≥ 0.08, level ≥ 250), the answer is `[]`. That was the right call in
  all three no-breakout practice weeks — and an empty list is the only
  answer that scores there.

The scoring model itself is a small logistic regression over binned
features (slope, R², level, favourites, session, age, spike share,
history length, second-half slope, coverage) plus slope×R² and
slope×level interactions. It was fitted on the 12 public practice
snapshots; the weights live in `weights.json`.

## Practice scores

Checked with the kit's own checker, bar 0.4 per practice case
(ex1 bar 1.0). 12 of 13 pass — **92 / 100 dev points**.

| case | week type | score | result |
| ---- | --------- | ----: | ------ |
| ex1  | example   | 1.000 | pass |
| p01  | quiet     | 0.390 | miss (by 0.01) |
| p02  | quiet     | 0.586 | pass |
| p03  | quiet     | 0.637 | pass |
| p04  | normal    | 0.624 | pass |
| p05  | normal    | 0.567 | pass |
| p06  | normal    | 0.658 | pass |
| p07  | viral     | 0.760 | pass |
| p08  | viral     | 0.936 | pass |
| p09  | viral     | 0.785 | pass |
| p10  | no breakout | 1.000 | pass (empty list) |
| p11  | no breakout | 1.000 | pass (empty list) |
| p12  | no breakout | 1.000 | pass (empty list) |

p01 is the honest miss: one of its two breakouts was a 3-day-old launch
already declining day over day (1,195 → 954 → 810) that then grew 4×
in the following month — the kind of late riser nothing in the snapshot
shows. Leave-one-case-out validation over the 12 practice snapshots
gives the same picture (88/96), so the model isn't just memorising the
practice set.

## Run it

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.json out.json   # or pass the paths explicitly
```

Runs in ~0.06 s on the largest practice snapshot (2 s cap), same bytes
every run.
