# Current state — 2026-12-30

**Handover snapshot:** RocketPreTrain main at `a08369aacc89e7724138edb55196b82d4d9836a4` before this documentation (demo-aware collector fix). Repo source verified; local Windows files, B2 objects and latest training logs were not independently inspected in this handover. User reports and prior recorded experiments are explicitly identified.

## Primary project goal
The model is a policy initialisation for a later custom PPO/self-play system, not an end-to-end imitation-only product. User wants convincing car mechanics and gameplay first, and is willing to sacrifice meaningless top-1 accuracy gains. Eventually compare PPO learning rate from BC vs random initialisation, using compatible simulator observations. 1v1 only at present.

## Latest result: the big run with separate feed-forward networks (29 Dec 2026)
Jobs `036-big-run-own` (code `d8321ad`, from quarter 17 on `3d5057e`) and `036-big-run-own-scores`, logs in `results/` on `claude/pc-results` (scores in commit `18adb32`). `remote/all_improvements.py --all --nexto --plain --before with-Nexto --ffn own`: the shards, plays, order, steps and recipe of the big run below, but every entity has a feed-forward network of its own (23.9M weights instead of 7.1M). 760M rows in 10.6 hours, matches after the passes included, in two sittings. Bot "big run bot own FFNs", `checkpoint_v4_all-improvements-with-Nexto-plain-own-FFNs_all-mean_20.pt`, the other passes are `_4`, `_8`, `_12` and `_16`. One training. 256 games a match, network alone at temperature 0.5.

| Bot with own FFNs | Against | Won-drawn-lost | Goals per game (SE) |
|---|---|---|---|
| after pass 1 (152M rows) | big run bot after pass 1 | 127-35-94 | +0.52 (0.19) |
| after pass 2 (304M) | big run bot after pass 2 | 143-22-91 | +0.76 (0.19) |
| after pass 3 (456M) | big run bot after pass 3 | 129-36-91 | +0.66 (0.20) |
| after pass 4 (608M) | big run bot after pass 4 | 114-30-112 | -0.01 (0.21) |
| finished (760M) | the finished big run bot | 128-36-92 | **+0.60 (0.20)** |
| finished | the ten-shard bot with Nexto's rows (39M) | 211-17-28 | **+3.27 (0.19)** |
| finished | the real Nexto | 73-29-154 | **-1.43 (0.21)** |
| finished, at temperature 0.3 | the real Nexto | 52-35-169 | worse, as with the big run bot |

- **It is the best bot now**, by a small step: 0.60 goals a game over the big run bot, about as much as the 0.32 (0.20) after 39M rows in job 033 promised. Four of the five matches say the same, the one after pass 4 was level. It's one training of each kind, and a match's standard error doesn't hold how much two trainings of the same kind differ.
- **Charlie's eye** (29 Dec): after one match of the save of quarter 19 "the improvement tbh is not noticable", later, of the finished bot against the finished big run bot, "clearly a step up". The match against the real Nexto was "awesome".
- **Loss on unseen games** is lower than the big run bot's (in brackets) and fell to the end: people 3.0736 (3.0993), Nexto's play 2.1951 (2.2356). The person's move is the likeliest in 30.5% of the rows. On Nexto's play it rose at quarters 15 and 16, from 2.2177 to 2.2304, and fell again as the learning rate fell. So the larger network learned nothing by heart that shows.
- **Against the real Nexto** it scores 4.15 and concedes 5.58 a game. The big run bot scored 4.14 and conceded 5.97, so what it gained is in defence, if it isn't chance: the two results differ by 0.40, and the error of such a difference is about 0.28. Within 6 s of a kick-off it's ahead, 0.80 to 0.32. Nexto's touches bring the ball 650 towards the goal, the bot's 254, so the gap in open play has the same form as before.
- **Style** hardly changed (match against the big run bot, that one's number second): shots 2.95 and 2.63 a minute, touches off the ground 50 and 52%, boost used 340 and 337 a minute (people 433 to 567), near the ball 15 and 14% of the time (6 to 12), at top speed 9 and 9% (12 to 22), how unlike the average person 1.25 and 1.23 (people among themselves 0.78). So it uses too little boost, is too slow and stays too close to the ball, just like the one before.
- The match with both views against the real Nexto isn't in the log, the window was closed before it ended.
- **How often the played move is among its likeliest** (job `037-top-moves-and-count`, unseen games): people's 30.5% for the likeliest, 53.4% for the top 3, 63.8% for the top 5, 83.8% for the top 16. Nexto's 52.8, 77.0, 84.6 and 96.5%. More in ARCHITECTURE.md, "How low the loss can get".
- In PPO it's 15% slower to train than the usual network (job 033).

## Which network comes next: four with five tokens, and how fast they run (30 Dec 2026)
After the same 19.4M rows (jobs 047 to 049, one training each, 256 games, error 0.19) EiT-4 (four full blocks on five tokens) is level with 2 and 4 (+0.12 for that one, encoder and decoder blocks) and with the best bot's kind of network (-0.09), and ahead of 1 and 3 (-0.47) and EiT-3 (-0.51). Charlie stopped that test to have speed counted too. On kernels of our own all four learn 2.5 to 2.7 times as fast as with PyTorch's (job 052), 1 and 3 with 159,261 rows a second and EiT-4 with 100,432, and a bot trained on them is as strong (job 053). So 1 and 3 sees about 1.6 times as many plays in the same time. Whether that makes up for its smaller network is what `remote/equal_minutes.py` asks: the same minutes for all four, twice, everyone against everyone. It ran on 31 Dec (job 055). After 10 minutes each all four have the same loss on unseen games (3.186 to 3.188 for people's). **But its matches don't count:** the new quick matches said the opposite of the usual ones about the same bots, and the check in front of them was too weak to notice. The likely cause is found and repaired: at every kick-off their simulator told the bots that their wheels were in the air (RLGYM.md). The trainings are kept, a stricter check is built, and only the matches have to run again. The scores of all earlier jobs come from the usual matches and aren't touched by this. Numbers in ARCHITECTURE and EXPERIMENTS, how it works in OPERATIONS.

## In the lab: predicting the future during BC, for PPO (29 Dec 2026)
Small bots (0.48M weights) that also predict what comes next during BC (La-JEPA's latents, or who scores next) are level with normal ones after BC, but after the same normal PPO they win by about 2 goals a game at equal total time (three pairs: +1.79, +2.39, +1.82). The lead is still there after 32M decisions of PPO (+2.6, two pairs). Predicting only during PPO doesn't help. Predicting 3 to 10 seconds ahead instead of one gains as much and teaches the same about the game, so the 1-second version alone is recommended. A diffusion transformer that predicts 0.3 to 10 s ahead (30 Dec) was tried on the PC at 64x2 and 128x4 (3.2M weights), three trainings each: against normal BC +0.80 (0.41) and +0.49 (0.59), against the simple predictor -1.19 (0.31) and -2.20 (0.46), against itself without diffusion -0.32 (0.33) and -0.71 (0.41). So the simple predictor stays, and it's ahead at 128x4 too. Beside the simple predictor it adds nothing. It's a head on top of the bot, not built into it as in the La-JEPA paper, and one lab bot built the paper's way did no better. Not tried in a network of the big bot's size. All numbers: [LATENTS.md](LATENTS.md).

## Earlier result: feed-forward networks per entity (jobs 033 and 035, 28 Dec 2026)
After 39M rows a network with an own feed-forward network for each entity (23.9M weights) beats the usual one (7.1M) by 0.32 (0.20) goals a game, 117-38-101, and foresees unseen games better, at 85% of its training speed. With a quarter shared by cars and ball side by side it's +0.19 (0.19). One training each, so likely but not certain (EXPERIMENTS.md). Then two networks in which cars and ball share their common physics in another way, the same 39M rows (job 035): one full shared network plus small own ones (`--ffn split`) beats three shared blocks followed by five with own ones (`--ffn first3`) by 0.64 (0.18), 132-29-95, and is level with own ones everywhere, 117-30-109, +0.05 (0.19). `first3` against own ones: 103-41-112, -0.15 (0.18). Charlie chose own ones everywhere for the big run, the section below.

## Earlier result: the big run, 109 shards (27 Dec 2026)
Jobs `030-big-run` (code `3e57af9`, from quarter 10 on `571ec72`) and `030-big-run-scores`, logs in `results/` on `claude/pc-results`. `remote/all_improvements.py --all --nexto --plain --before with-Nexto`: 113,933,005 best plays of 109 shards (all but number 10), five passes, 370,875 steps of 2,048 rows, 512 of them from Nexto's own play (15M rows, each seen about 12.7 times, labels of `remote/plain_nexto.py`). 760M rows in 8.8 hours of training, in two sittings. Bot "big run bot", `checkpoint_v4_all-improvements-with-Nexto-plain_all-mean_20.pt`, those of the other passes are `_4`, `_8`, `_12` and `_16`. One training. 256 games a match, network alone at temperature 0.5. "Current best" is the ten-shard bot with Nexto's rows of the section below (39M rows).

| Big run bot | Against | Won-drawn-lost | Goals per game (SE) |
|---|---|---|---|
| after pass 1 (152M rows) | current best | 141-28-87 | +0.85 (0.19) |
| after pass 2 (304M) | current best | 160-33-63 | +1.45 (0.20) |
| after pass 3 (456M) | current best | 181-30-45 | +2.19 (0.19) |
| after pass 4 (608M) | current best | 179-29-48 | +2.23 (0.18) |
| finished (760M) | current best | 196-21-39 | **+2.50 (0.19)** |
| finished, both views (`BothViews`) | current best | 198-21-37 | +2.71 (0.20) |
| after pass 1 | exact Nexto BC, 15M rows | 217-17-22 | +3.60 (0.18) |
| finished | exact Nexto BC, 15M rows | 242-3-11 | **+5.88 (0.20)** |
| finished, our picking rules on both sides | exact Nexto BC, 15M rows | 243-8-5 | +5.20 (0.17) |
| finished | the real Nexto | 63-26-167 | **-1.83 (0.20)** |
| finished, at temperature 0.3 | the real Nexto | 49-33-174 | -1.98 (0.18) |
| finished, both views | the real Nexto | 69-31-156 | -1.63 (0.21) |

- **It was the best bot until 29 Dec**, and the match against the current best is what counts (Charlie, 26 Dec, who expects a win over the real Nexto only from PPO).
- **It learned nothing by heart.** Loss on people's games that it hasn't seen fell after every quarter, from 3.337 to 3.102 after the 19th, its likeliest move is the person's in 30.1% of the rows instead of 26.5%. On Nexto's unseen play 2.653 to 2.239. The last two passes, with a falling rate, won only 0.3 goals (standard error 0.27), though that loss still fell. Whether the games or the longer training did it wasn't tested apart.
- **No play rule helps it any more:** with our rules on both sides it wins by 5.20 against the Nexto bot, without them by 5.88.
- **Kick-offs:** 0.69 goals a game better than the Nexto bot within 6 s, but 0.14 worse than the current best (0.06 against 0.20), which it beats by 2.64 in the rest of the game.
- **Style** against the current best (people's middle 80% in brackets): shots 2.95 a minute (1.89 to 4.30), the current best 2.16. Touches off the ground 50% (49 to 71), 45%. Boost used 348 a minute (433 to 567), 302. Small pads 7.4 a minute (8.8 to 14.0), 6.3. Near the ball 15% of the time (6 to 12), 14%. At top speed 9% (12 to 22), 8%. How unlike the average person: 1.19, the current best 1.37, people among themselves 0.78.
- **Against the real Nexto** it scores 4.14 and concedes 5.97 a game, the current best 2.75 and 7.83 (9-5-238 of 252, -5.08). Within 6 s of a kick-off it's ahead, 0.70 to 0.42. The gap left is in open play: Nexto's touches bring the ball 651 towards the goal, the bot's 245. A colder draw doesn't help here either.
- **Both views** win 0.2 goals more against the current best and 0.2 more against the real Nexto, each well within chance (0.28). The lab's 1.0 against the real Nexto didn't show. So matches and viewer stay with one view.
- A match beside the training halves its speed for 20 minutes, so between passes only the current best was played.

## Earlier result: people's rows with some of Nexto's play, and the real Nexto (26 Dec 2026)
Job `026-real-nexto-scores-and-trials` (code `f32478a`), log in `results/` on `claude/pc-results`. 256 games a match, network alone at temperature 0.5, one training of each bot. All bots learned from the same ten shards in 18,948 steps, the one with Nexto's rows took 512 of the 2,048 rows of every batch from Nexto's own play (5M rows, each seen 1.9 times).

| Bot | Against | Won-drawn-lost | Goals per game (SE) |
|---|---|---|---|
| with Nexto's rows | the same bot without them (magnified) | 160-35-61 | **+1.86 (0.20)** |
| with Nexto's rows | exact Nexto BC, 15M rows | 198-17-41 | +2.75 (0.20) |
| magnified view, people only | exact Nexto BC, 15M rows | 159-30-67 | +1.42 (0.19) |
| magnified view, people only | the same bot without it (smooth) | 110-42-104 | +0.18 (0.19) |
| smooth, people only | the real Nexto (`remote/real_nexto.py`) | 2-6-248 | -7.00 (0.19) |
| with Nexto's rows (job 030, code `3e57af9`) | the real Nexto | 9-5-238 of 252 | **-5.08 (0.19)** |
| exact Nexto BC, 15M rows | the real Nexto | 0-0-256 | -7.82 (0.18) |

- **The real Nexto is the yardstick now**, always playing its best move, in RocketSim. Our bots hold up against it at kick-offs (0.91 goals a game within 6 s, Nexto 0.47). The bot with Nexto's rows scores 2.75 and concedes 7.83 a game (people only 3.09 and 10.09). At temperature 0.3 it got 3-6-243 of 252, -5.86 (0.20), so the calmer draw that helped in the lab does harm here, if anything. The whole gap comes from open play.
- **Job 029** (code `d3f1b89`, 26 Dec): `remote/prepare_shards.py` made the rows of the 99 new shards in 47 minutes, none failed. 110 shards hold 115.0 million best plays. `remote/rlgym_check.py` with the bot that has Nexto's rows, on the PC: 18,000 of 18,000 rows and 18,000 of 18,000 moves the same to the last bit, in 2 games with 17 goals, 3,028 rows of overtime and 90 with a demolished car (RLGYM.md).

## Earlier result: steadier places of cars and ball (26 Dec 2026)
Jobs `023-smooth` and `024-smooth-scores` (code `ffa0c09`, `remote/all_improvements.py --fix smooth`, the second with `--scores --workers 6`), logs in `results/` on `claude/pc-results`. The recipe, ten shards, 39M rows and 18,948 steps of the section below. New: `remote/smooth_rows.py` takes the shaking out of the replays' places, and the four quarters of a pass share one order (the ten-shard run is one pass a quarter, so that part only matters for `--all`). Checkpoint `checkpoint_v4_all-improvements-smooth_10-mean_4.pt`. 256 games a match, both sides picking the same way:

| Smooth bot (39M rows) against | Picking on both sides | Won-drawn-lost | Goals per game (SE) | of it within 6 s of a kick-off | The bot of the section below |
|---|---|---|---|---|---|
| exact Nexto BC, 15M rows | network alone, temperature 0.5 | 165-35-56 | **+1.60 (0.19)** | +0.70 | +0.79 (0.20) |
| exact Nexto BC, 15M rows | our rules: lively with flicks, recorded kick-offs | 117-33-106 | +0.40 (0.18) | +0.01 | +0.11 (0.19) |
| all improvements, 39M rows | network alone, temperature 0.5 | 143-29-84 | +0.87 (0.21) | +0.02 | |

- **Open play got better this time**, +0.90 of the +1.60 come later than 6 s after a kick-off, before it was +0.22.
- **The dribbling is as it was**: within 250 units of the ball 18% of the time (8 of 10 people 6 to 12%), a touch speeds the ball towards the goal by 290 (Nexto bot 670), touches off the ground 33% (49 to 71%), flips 8.1 a minute (10 to 15), boost used 313 (433 to 567), clean landings 76.9% (Nexto bot 91.0%).
- Limits: one training of each bot. In the lab the same change won +0.27 (0.11) over six trainings, and two trainings of one recipe can differ by some tenths, so part of the gain may be luck. The SE covers the games, not the training. The steadier places read five rows after the moment, see DATASET for the check that they tell the bot nothing of the future.

## Earlier result: a copy of people beats the Nexto bot by its network alone (25 Dec 2026)
Jobs `020-all-improvements` and `021-all-improvements-scores` (code `f069c76`, `remote/all_improvements.py`), logs in `results/` on `claude/pc-results`. The same ten shards and the same 39M rows as "no spin on time" after four passes, only the recipe is new (EXPERIMENTS, "All improvements in one bot"). Checkpoint `checkpoint_v4_all-improvements_10-mean_4.pt`. 256 games a match, both sides picking the same way:

| New bot (39M rows) against | Picking on both sides | Won-drawn-lost | Goals per game (SE) | of it within 6 s of a kick-off |
|---|---|---|---|---|
| exact Nexto BC, 15M rows | network alone, temperature 0.5 | 136-32-88 | **+0.79 (0.20)** | +0.57 |
| exact Nexto BC, 15M rows | our rules: lively with flicks, recorded kick-offs | 111-39-106 | +0.11 (0.19) | +0.04 |
| no spin on time, 39M rows | network alone, temperature 0.5 | 235-9-12 | +4.93 (0.22) | +1.66 |

"no spin on time" lost the first of these by 3.49.

- **Most of the lead comes from the kick-offs**, which it learned. In open play the two are about even, and with recorded kick-offs on both sides it's a draw.
- **Playing style** (network alone against the Nexto bot, in brackets what 8 of 10 people do): full boost tanks 3.7 a minute (3.2 to 5.3), shots on goal 2.9 (1.9 to 4.3). Still unlike people: within 250 units of the ball 17% of the time (6 to 12%), flips 7.7 a minute (10 to 15), touches off the ground 31% (49 to 71%), boost used 318 a minute (433 to 567). A touch speeds the ball towards the goal by 294, the Nexto bot's by 648. Charlie sees the same: it dribbles all the time, slows down towards the goal, and its flicks don't work.
- **It didn't learn its games by heart** (job `022-loss-check`, `remote/first_touch.py`, code `eebfa4f`). The loss on unseen games that job 020 printed rose from quarter to quarter, 3.66, 3.83, 4.14, 4.76. That number also counted the rows before the first touch, 8%, where the bot learned other kick-offs than these replays have. Counted apart, 377,000 rows after the first touch each from shard 0, which all three learned from, and shard 10, which none has seen:

| Bot | Loss in shard 0 | Loss in shard 10 | Before the first touch, shard 10 |
|---|---|---|---|
| all improvements, 39M rows | 3.155 | 3.243 | 22.45 |
| no spin on time, 39M rows | 3.189 | 3.267 | 3.34 |
| no spin on time, 155M rows | 3.104 | 3.335 | 3.37 |

  Compare the gap within a bot, not the bots with each other: only the new one is told of the next full tank, from later rows.
- Limits: 2.6 times as many rows as the Nexto bot. One training run. The parts of the recipe weren't separated on the PC. The full tank that the bot is told of in training comes from later rows, in play a small network draws it.
- In job 021 clean_shards.py warned "invalid value encountered in divide". The rule against jumps before a kick-off left a bot that was sure of a jump nothing to choose from. With recorded kick-offs that changes nothing, "steady" stopped jumping and boosting. Fixed in `45a3bb7`.

## Earlier result: 155M rows beat the Nexto bot with our rules, not without them (25 Dec 2026)
Runs `014-train-on` (`78b12ad`), `016-new-games` (`2576116`) and `018-fair-scores` (`8b1c32a`), logs in `results/` on `claude/pc-results`. "no spin on time" went on from pass 4 (39M rows) to pass 16 (155M rows) on the same ten shards, now with half of the plays in the left-right mirror. All matches are against the exact Nexto BC bot after epoch 3 (15M rows), 256 games, both sides picking the same way:

| Human copy | Picking on both sides | Won-drawn-lost | Goals per game (SE) | of it within 6 s of a kick-off |
|---|---|---|---|---|
| 155M rows | our rules: lively with flicks, recorded kick-offs | 130-40-86 | +0.61 (0.19) | +0.02 |
| 39M rows (job 012) | the same | 61-39-156 | -1.21 (0.16) | -0.01 |
| 155M rows | network alone, temperature 0.5 | 48-32-176 | -2.14 (0.20) | -1.23 |
| 78M rows | network alone, temperature 0.5 | 38-26-192 | -2.54 (0.19) | -1.23 |
| 39M rows | network alone, temperature 0.5 | 25-20-211 | -3.49 (0.19) | -1.39 |

- **The network alone is what counts.** Charlie doesn't want hand-written rules in the final bot, they are for finding weak points. So this human copy hasn't beaten the Nexto bot.
- **The loss no longer tells who plays better.** On 160 games of shards it has never seen the loss was lowest after 39M rows (3.213) and rose to 3.278 at 155M, while the bot got 1.35 goals a game better. On games it learned from the loss fell on to 3.038. `remote/train_on.py --new-games` repeats this check.
- The step up of the loss after pass 4 comes from the mirror, not from the restart. People are one-sided, and the bot can't see that a row is mirrored. In small trainings on one shard a plain restart left the loss as it was (3.580 to 3.574) and the mirror raised it (3.601). It costs no matches: small bots with the plain mirror win 1,321-1,153 against no mirror and 1,329-1,140 against bots that are told when a row is mirrored.
- Limits: ten times as many rows as the Nexto bot. One training run. The mirror and the longer training weren't separated on the PC.

## Earlier result: recorded kick-offs and livelier picking (25 Dec 2026)
Runs `009-watch-longest` (`b68e3ea`) and `012-score-flicks` (`remote/kick_off_check.py`, `8192fb2`), logs in `results/` on `claude/pc-results`. "no spin on time" after 39M rows (`..._5d25-lead21-mean_4.pt`) against the exact Nexto BC bot after epoch 3 (15M rows), 256 games a match. The weights are the same in every line, only the way the moves are picked differs:

| Human copy picks | Nexto bot picks | Won-drawn-lost | Goals per game (SE) | of it within 6 s of a kick-off |
|---|---|---|---|---|
| steady | steady | 12-14-230 | -3.89 (0.18) | -1.12 |
| steady, recorded kick-offs | steady | 49-39-168 | -1.82 (0.18) | +0.19 |
| lively with flicks, recorded kick-offs | steady | 89-35-132 | -0.85 (0.20) | +0.22 |
| lively with flicks, recorded kick-offs | the same way | 61-39-156 | -1.21 (0.16) | -0.01 |

- **Recorded kick-offs** (`remote/kick_offs.py`): until the ball has been hit the bot drives a recorded run-up of a person. Without them the bot stopped before the ball in 60% of the side, 39% of the off-centre and 1% of the centre kick-offs (512 kick-offs, slower than 500 after having been faster than 800). The old rule kept it from jumping and held full throttle only until 1,000 units before the ball.
- **Lively** (`remote/calm.py`, `own`): wheel, throttle, air stick and flip direction come from squared odds, but boost, slide and jumps come as often as the bot's own odds ask for. **Flicks** (`carry`): while the ball lies on the roof the odds of a jump add up until it comes, then those of a flip.
- Limits: the run-ups are replayed, not learned. How much lively and the flicks win separately wasn't measured on the PC. The human copy has read 2.6 times as many rows as the Nexto bot. One training run of each.

## Copies of people from the ten shards (25 Dec 2026)
Run `007-human-copies` (`remote/clean_shards.py`, code `fd1e3b1`, log in `results/` on branch `claude/pc-results`, 4.5 hours). Six new bots, each trained on the same ten shards (seed 67, 38.8M row reads, about 20 minutes) with corrected orientation. 256 headless five-minute games per match, sides swapped. The bots pick their moves in one of three ways: "calm" and "steady" press a button only when it is likely enough (`remote/calm.py`, steady works on squared odds), "sharp" draws at temperature 0.5. Checkpoints: `checkpoint_v4_<bot>_5d25-lead21-mean_<pass>.pt` in the nested folder. They hold the last weights (`model`) and their running mean (`average`), and matches use the mean unless a name says "last".

**The best human copy, "no spin on time", beats the exact Nexto BC bot when both pick the same way.** It learns from the best quarter of the plays (four passes) with V2 labels on their own row, and doesn't see its own turn rates.

| Same picking on both sides, against exact Nexto BC epoch 1 | Won-drawn-lost | Goals per game (SE) |
|---|---|---|
| no spin on time, steady | 186-24-46 | +1.84 (0.14) |
| the same with its last weights, as the Nexto bot has, steady | 162-37-57 | +1.40 (0.15) |
| best plays, steady | 94-46-116 | -0.40 (0.14) |
| no spin (labels one row later), steady | 73-58-125 | -0.52 (0.14) |
| V4 of 24 Dec, steady | 58-35-163 | -1.32 (0.16) |
| no spin (labels one row later), calm | 173-36-47 | +1.70 (0.16) |

What each change gave, new bot against the one without it:

| Change | Match | Goals per game (SE) |
|---|---|---|
| Calm picking instead of drawing every move | V4, 246-8-2 | +5.19 (0.19) |
| V2 labels instead of V4 labels, both shifted | calm, 207-22-27 | +2.40 (0.15) |
| Best quarter of the plays, four passes | calm, 150-31-75; sharp, 124-35-97 | +1.29 (0.18); +0.41 (0.15) |
| V2 labels on their own row instead of one row later | sharp, 233-8-15; steady, 221-21-14 | +4.75 (0.18); +3.98 (0.19) |
| Running mean of the weights | sharp, 153-33-70; steady, 142-36-78 | +1.15 (0.18); +0.82 (0.16) |
| V4 labels from two rows later | calm, 27-28-201; sharp, 164-37-55 | **-2.41** (0.15); +1.53 (0.17) |
| Timing repair of the rows, on top of that | calm, 32-51-173 | **-1.54** (0.12) |
| Own turn rates hidden, labels one row later | calm, 79-45-132; sharp, 103-37-116 | **-0.79** (0.17); -0.30 (0.17) |

Limits:
- **Not equal training.** The Nexto bot had read 5M rows, the human copies 39M. After about as many rows the Nexto bot is far ahead, see the next section.
- The order depends on how the bots pick. "no spin" wins 173-36-47 when both are calm and loses 73-58-125 when both are steady, so quote a result only together with its picking rule.
- One training run per bot. The standard errors cover the games, not another seed.
- Copies of people may not jump on their way to a kick-off ball, a rule outside the network. It was worth +0.80 (0.18) to "no spin", calm. The Nexto bot plays without it.
- The matches where the Nexto bot draws its moves and the other bot doesn't (up to 241-10-5) are in the log. They aren't a fair measure.
- Hidden turn rates with labels on time were never played against visible turn rates with labels on time, so how much of the best bot's strength comes from hiding them is unknown on the PC.

## After as many rows the Nexto bot is about 5 goals ahead (25 Dec 2026)
Run `008-equal-training` (`remote/equal_training.py`, code `2312288`). The longest trained Nexto bot on the PC is epoch 3, 15.1M rows. The pass of "no spin on time" that comes closest has seen 19.4M. Same network, batches and picking. 256 games, seen from the copy of people:

| Match | Won-drawn-lost | Goals per game (95% interval) |
|---|---|---|
| 19M rows against Nexto 15M, both calm | 1-13-242 | -4.64 (-4.95 to -4.34) |
| the same, both steady | 2-7-247 | -5.45 (-5.82 to -5.10) |
| the same with its last weights and no kick-off rule, both calm | 3-4-249 | -6.39 (-6.75 to -6.02) |
| 10M rows against Nexto 10M, both steady, 128 games | 4-5-119 | not in the log yet |

So the win over epoch 1 in run 007 came from eight times the training. Of the 5.45 goals 1.1 fall in the first 6 seconds after a kick-off. The copy of people pushes the ball along instead of flipping into it: calm / steady it touches the ball 73 / 91 times a minute and flips 4.0 / 2.4 times, the Nexto bot 34 / 32 and 9.8 / 10.0. People in public top-rank games flip 12 times (8 of 10 people: 10 to 15, `remote/people_style.json`). Small bots had put the gap at about 2.4 goals after as much training, so they are too kind to copies of people here too. One training run per bot.

Charlie watched both on 25 Dec: the Nexto bot is clearly better, the copy of people a huge improvement on the earlier ones. Small misses can be left to PPO later. What counts now is how the bot plays.

## Earlier result: V4 retrained with the orientation fix (24 Dec 2026)
Run `003-v4-orientfix-epoch1` (code `84a57a2`, log in `results/` on branch `claude/pc-results`). Same ten shards, 38,805,676 rows, row order, V4 labels, model and optimiser as the old V4 run; only the observations differ. New cache signature `4724b301bccf53c49342`, new checkpoint `checkpoint_v4_orientfix_1.pt` in the nested folder next to the old ones. Final logged training CE 3.0037, top-1 agreement 35.42% (step 18,800). Of the old training rows, 69.0% had at least one clearly wrong feature and 40.3% had the ball direction off by more than 15 degrees.

32 headless five-minute games per pairing, sides swapped, no overtime, both bots sampling at temperature 1, epoch 1 of every run (`compare_bots.py`, seed 0):

| Pairing | Won-drawn-lost | Goal difference per game (95% interval) |
|---|---|---|
| New V4 vs old V4 | 29-1-2 | +3.38 (+2.56 to +4.19) |
| Old V4 vs Nexto BC | 0-1-31 | -5.09 (-6.06 to -4.19) |
| New V4 vs Nexto BC | 4-4-24 | -1.84 (-2.56 to -1.16) |

Against the old V4, the new one had 19.2 vs 10.1 touches per minute, 83.9% vs 65.4% clean landings, and 1.1% vs 4.9% of the time stuck on its roof or side. The flip was therefore a large part of the gap to exact Nexto, not all of it. Limits: one training run per condition, the old run's seed was not recorded, the intervals cover game-to-game variation only, and Nexto BC differs in labels, actions, state distribution and exposure. Later epochs have not been trained on the fixed data.

`remote/watch.py` plays these bots in RLViser with the same rule for both sides.

## Earlier result: exact Nexto BC
**User reports:** collection completed. Epoch 1 was dramatically better than every prior IDM policy in the visualiser; specifically user said it “obliterates any previous IDM one we've done completely.” Asked how to view epoch 3. No standardised match results, E3 numeric metrics or final epoch completion supplied. Do not invent them.

- Data root actually used: `data/nexto_exact_v3/` (NOT the CLI default `data/nexto_exact/`).
- 5,000,000 train + 250,000 validation player-perspective rows, 21 parts of 250,000 rows, 4 worker processes. Completion was observed by user; latest partial log showed 12 parts done in 713s, ~4,200 rows/s. Main training ~5 four-worker waves plus final validation part; do not guarantee timing on different hardware.
- Native Nexto 90 discrete actions from working local adapter. Near-greedy beta 0.95 (not deterministic beta=1); no exploratory action substitutions, exact selected/executed action labels for live cars. Random seeds separate parts, train vs validation; complete games within parts except final truncation. Note possible repeated kickoffs/near-duplicate trajectories despite seed separation; quantify if necessary.
- Live RocketSim `ObservationBuilder.from_sim` (same as viewer). Stored FP16 observations, uint8 labels. Same five-token transformer, changed final head to 90, hard CE. Same AdamW defaults and 2048 batch size, BF16 when supported. Train from scratch.
- Training location: `checkpoints/nexto_exact/epoch_001.pt` ... `epoch_007.pt`, `best.pt`, `history.json`. Existing E1 verified by user successfully viewing it; E3 requested for playback. Inspect actual files before assuming E7 exists. Checkpoint embeds table and collection manifest.
- Exact collector ignores stale last_controls only for demoed cars (verified RocketSim source behaviour); excludes self-demo intervals with dead start or end, preserving live opponent perspective. Audits strict equality for live cars on periodic individual physics ticks. Preflight forced demolition passed on user PC; collection completed after previous failures. Earlier partial directories `data/nexto_exact` and `data/nexto_exact_v2` were failed runs, not usable training sets.
- Current visualiser uses CPU by default, no network or B2 downloads. `rlviser-py` had to be installed in RocketPreTrain's own venv. The default uses existing RocketBC executable directory. Review seed, temperature, side, policy types when comparing.

## Earlier baseline (human replay BC)
Same 10 GC shards (indices 0–9), approx 38,805,676 trained rows per epoch (two perspectives where valid). Both V2 and V4 label runs train fresh with same architecture/prepared obs but not known to have matched initial random weights. V2 E1 cumulative accuracy 28.17%, loss 3.3177. E2 early ~30%; E3 early 31.29%. V4 E1 step ~13,740 cumulative accuracy ~34.35%, loss ~3.066. V4 labels improve top-1 agreement on this training objective, but user reports inferior dynamics, inconsistent mechanics, poor dashes, undercooked gameplay even after E7, as in V2. Visual impressions: can push ball toward opposing goal; kickoff often at least one car hits ball; weak control. Not formal match evidence.

E1–E7 checkpoints:
- V2 originally `checkpoint_1.pt` through `checkpoint_7.pt` (current main saves new V2 runs under `checkpoint_v2_new_*`).
- V4 `checkpoint_v4_1.pt` through `checkpoint_v4_7.pt`.
- V4 actual labeler is **V4 mixed pilot epoch 3** (22 MB SeqIDM), not V4.1/4.2 larger capacity.
- V4 overlay reuses precisely the V2 observation cache + source row/perspective; preserves identical jump-bit correction. No expensive observation reconstruction for V4 if base cache already exists.
- The ten-shard BC loop does not implement a held-out validation dataset; logged accuracy is training agreement. Latest Nexto loop has dedicated validation.

## What we can infer
The successful exact Nexto experiment makes it unlikely that the existing student architecture is intrinsically incapable of learning relevant mechanics. It establishes viable **native live-obs + exact actions + Nexto state distribution + 90 classes** imitation. It does NOT isolate noisy IDM, 279 classes, human behavioural entropy, or replay state/feature mismatch individually. Nexto's teacher internally sees native inputs and previous controls, which the student does not have; student single-state sufficiency is only empirical for that distribution.

Seven epochs over ~38.8M is ~272M human BC training row exposures. One Nexto epoch = 5M, roughly 54x fewer exposures. The numbers establish exposure disparity, not an apples-to-apples quality or sample-efficiency ratio due to confounds.

## Critical unresolved issues
1. **Orientation flip: CONFIRMED on real data and fixed in code, 2026-12-24.** Raw v2-15hz shards store car (fwd, right, up) with pitch and roll negated, and the loader used them as is. **All V2 and V4 human BC checkpoints (`checkpoint_*.pt`, `checkpoint_v4_*.pt`) were trained on this.** Evidence (run `002-orientation-find`, `results/` on branch `claude/pc-results`): on side walls the roof pointed into the arena in 0.0% of samples as stored and 100.0% with the fix (gc shard_00000, 12,622 samples); the prepared training blocks were also 0.0% (8,399 samples). Flat-ground features are unaffected, so this does not by itself explain weak ground driving. `bc_loader.fix_orientation` corrects it and `test_orientation.py` checks replay against live features. The retrain result is at the top of this page.
   Still open: ~19% of moving human rows reportedly have frozen car physics (RocketIDM AGENTS.md), plus reconstructed mechanics, pad timers and the environment clock.
2. IDM timing/coverage: asynchronously replicated physics, counter vs impulse lag, 15Hz multiple-input aliasing, and uncertain aerial pitch/yaw/roll. Good partial-human metrics are not full-controller accuracy.
3. Ground action aliases, sparse top-16 tail mass, 279 action table semantics, previous action/history partial observability. Compare exact remapped 279 against 90 under controlled conditions.
4. Need quantitative closed-loop mechanics benchmark, against teacher and on controlled situations (kickoffs, recovery, dribbles, saves, dashes, wall/air play), teacher-forced accuracy and short counterfactual transition fidelity. Goal/win rate alone is misleading at low competence.
5. Need obtain actual Nexto `history.json`, table checksum, checkpoint training status and local Nexto adapter path before further experiments. No reason to restart successful collection.

For concrete experimental order, see ROADMAP.md.
