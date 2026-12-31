# Predicting the future beside the moves (La-JEPA), for PPO — 29 Dec 2026

**Question (Charlie):** does predicting future latent states, as in La-JEPA (arXiv 2611.08156), help the bot in PPO, for the same compute? The paper itself has no reinforcement learning in it, only imitation. Wanted from it is knowledge of the game: positioning, attack, defence, protecting the goal.

**Scope:** small bots of the lab (entity transformer 64 wide, 2 blocks, feed-forward networks of its own per entity, 0.48M weights), BC on the best quarter of 1,200 public games (2.57M rows), then PPO against itself with goals only, held near its start (KL). Whether it holds in a big network isn't known. Code: `model/foresee.py`, `remote/foresee_ppo.py`, tests in `remote/test_foresee.py`. Raw matches, scripts and bots: `/mnt/project-files/investigation/shared/jepa/` (lab only).

A score is goals per 5-minute game, networks alone at temperature 0.5, with the standard error of the games in brackets. The lab's fast simulator is RocketSim 2.1.1, so don't mix these scores with others. In all PPO here, in the lab and on the PC, and in its matches, the first row of each kick-off said that the wheels are in the air (found on 31 Dec 2026, RLGYM.md). That was so for all bots alike.

## The kinds of bots
| Name | BC | Steps | ms a step |
|---|---|---|---|
| N | moves only | 17,500 | 87 |
| L | and the tokens of the moment 4, 8 or 15 decisions later (0.27 to 1 s), told what both players press until then. Target: a slow copy of the network, no gradient. Weight 1 | 10,000 | 167 |
| V | and whether there is a goal within 3.5, 6.8 and 11 s, and whose. From rows anywhere in the games, half a batch more. Weight 1 | 14,000 | — |
| F | and which of 256 kinds of situation comes in 3, 6 and 10 s, or a goal before that, not told any presses. Cross-entropy, weight .3. Kinds: k-means of what L_2 thinks of 1 to 2 s of that future, in both mirror views (`remote/foresee_kinds.py`) | 13,450 | 124 |
| Z | both L's and F's | 7,900 | 211 |
| W | as Z, but only the goals within 3, 6 and 10 s, no kinds of situation | 7,900 | 159, other machine |

So L, V, F, Z and W had about the same time, and N about 10% less.

## BC alone
L against N at equal time -0.03 (0.10), against a normal bot with L's number of steps +0.59 (0.10), 768 games and two trainings a side each. Not telling it the presses: -0.08 (0.10). A head for the other player's move on top: -0.40 (0.10).

## BC, then the same normal PPO
256 matches of 96 decisions a round, Adam from 2e-4 so that a round moves the bot by a KL of .01, 2 epochs of 4,096 rows, clip .2, entropy .003, gamma .995, tether .03, the first 5 rounds only the critic. 15 minutes of processor time without those (about 3.8M decisions), 256 games a match. In PPO the extra heads aren't used, so all kinds cost the same.

| Pair | L then PPO v N then PPO |
|---|---|
| 0 | 168-33-55, +1.79 (0.18) |
| 1 | 189-16-51, +2.39 (0.20) |
| 2 | 177-24-55, +1.82 (0.19) |
| mean | **+2.00**, 0.19 between trainings |

Along the way, after the same number of decisions, 256 games each:

| Decisions | Pair 0 | Pair 1 |
|---|---|---|
| 1.5M | +1.72 (0.19) | +2.03 (0.17) |
| 3M | +1.55 (0.19) | +2.17 (0.19) |
| end, about 3.8M | +1.79 (0.18) | +2.39 (0.20) |

Repeated in RocketSim 2.2.1 with other PPO seeds, 128 games: pair 0 +1.91 (0.23) and pair 1 +1.81 (0.25) after 1M decisions, pair 1 +1.60 (0.27) after 2M.

### With more PPO, does the lead stay? (Charlie's question)
Yes, up to 32M decisions. Pairs 0 and 1 again, the same PPO without the tether from about 3.5M decisions on (`tether=0`), LNX against NNX at 58 saves, one per million decisions (128 games, or 256 at 5, 8, 12, 16, 20, 24, 28 and 32M). Means over the saves, in brackets the error by their scatter:

| Decisions | Pair 0 | Pair 1 | Mean |
|---|---|---|---|
| 4M to 8M | +1.76 (0.23) | +2.82 (0.07) | +2.29 |
| 9M to 14M | +2.31 (0.23) | +1.92 (0.15) | +2.11 |
| 15M to 20M | +1.79 (0.08) | +1.43 (0.17) | +1.61 |
| 21M to 26M | +2.30 (0.19) | +2.50 (0.12) | +2.40 |
| 27M to 32M | +2.45 (0.27) | +2.74 (0.24) | +2.59 |

A straight line through all of them: level +2.20 (0.08), slope +0.17 (0.09) per 10M decisions. One save lies 0.6 from the line, twice what 128 games explain, so a trend can't be read from single saves: at 20M (+1.91, +1.04) it looked like a slow fade, and that was told to Charlie and taken back. At 20M all four runs were stopped and went on from their full state, only the matches in progress began anew.

The same bots against one that stands still, NN_2 after 3M decisions, 128 games each (0.3):

| Decisions | LNX_0 | NNX_0 | LNX_1 | NNX_1 |
|---|---|---|---|---|
| 5M | +4.55 | +1.93 | +4.12 | +1.09 |
| 12M | +4.49 | +2.77 | +5.41 | +3.98 |
| 20M | +5.47 | +4.45 | +5.45 | +4.89 |
| 32M | +6.53 | +5.86 | +7.04 | +4.47 |

### The other kinds after 3M decisions (256 games each)
| Match | Pair 0 | Pair 1 | Pair 3 | Pair 4 | Pair 5 | Mean | Error by the pairs |
|---|---|---|---|---|---|---|---|
| L v N | +1.55 (0.19) | +2.17 (0.19) | +1.67 (0.19) | | | +1.80 | 0.19 |
| V v N | +1.79 (0.18) | +1.40 (0.17) | | | | +1.59 | |
| F v N | +2.31 (0.19) | +1.92 (0.18) | | | | +2.11 | |
| V v L | +0.52 (0.19) | -0.82 (0.20) | | | | -0.15 | |
| F v L | +0.65 (0.19) | -0.79 (0.20) | | | | -0.07 | |
| Z v L | +0.73 (0.19) | +0.78 (0.22) | -0.20 (0.20) | +0.12 (0.2) | +0.38 (0.2) | +0.36 | 0.19 |
| W v L | +0.15 (0.20) | -0.52 (0.20) | +0.27 (0.21) | | | -0.03 | 0.25 |
| Z v W | +0.57 (0.21) | +1.11 (0.19) | -0.65 (0.17) | | | +0.34 | 0.52 |

Every kind of looking ahead in BC beats normal BC after PPO, in every pair played. After two pairs Z looked better than L and the kinds of situation looked like the reason, the third pair took both back. Before pairs 4 and 5 were played it was settled that Z counts as better only if the mean of all five is above 2.8 of its standard errors. It's 2.0, so that isn't shown. Z's and F's kinds need a finished L bot as the teacher, which isn't in their time.

**LN_0 is a weak bot of its kind**, about 1.2 goals below the other four L bots, so every match of a pair 0 above flatters whatever plays against L. Therefore each bot after 3M decisions also against all five L bots, 128 games a match, the error from the spread of the trainings on both sides:

| Kind | Bots | Against L |
|---|---|---|
| Z, latents and kinds of situation | 5 | +0.36 (0.35) |
| W, latents and goals | 3 | -0.15 (0.36) |
| F, kinds alone | 4 | -0.37 (0.27) |
| V, who scores next, alone | 2 | -0.59 (0.26) |
| P, plain later positions instead of latents | 2 | **-1.77 (0.24)** |

So V is probably somewhat behind L, not level as the two pairs above said. Z, W and F can't be told apart from L. Foreseeing plain positions is clearly worse.

**How far ahead** (latents, two bots each, against the five L bots in the same way; L itself draws 0.27, 0.53 or 1 s): 0.27 s alone -0.10 (0.31), 1 s alone -0.23 (0.43), 0.27 to 2 s -0.31 (0.45). After BC alone all three are level with L (-0.01, -0.03 and -0.09, error 0.10). So no horizon is shown to be better, and two bots each only show differences above about 0.8. 0.53 s alone wasn't tested.

## Do the 1-second version (L) and the high-level one (F) teach the same thing? (Charlie's question)
For the high-level side yes, and L also teaches details that F doesn't. The yardstick is always two bots of the same kind with other seeds.

**What the network knows after BC.** Its tokens are frozen, small readers learn from 300,000 rows of the training games and answer on 80,000 rows of 40 unseen ones. Means of 2 N, 4 L, 4 F, 3 G and 2 Z bots. G is F with kinds that no bot had a hand in: k-means of where the ball and both cars are (13,450 steps too). The first five are areas under the ROC curve. "Moves" is the share of the variance of the way that is explained. "Kind" is F's own task, log loss.

| | N | L | F | G | Z | two L | two F | L and F | L and G |
|---|---|---|---|---|---|---|---|---|---|
| I go back, 4 s | .846 | .929 | .931 | .932 | .936 | .937 | .937 | .937 | .938 |
| the other goes back, 4 s | .814 | .915 | .916 | .923 | .926 | .928 | .927 | .930 | .931 |
| I challenge, 4 s | .777 | .828 | .828 | .828 | .836 | .836 | .834 | .837 | .837 |
| who scores, goal 5 to 10 s away | .720 | .799 | .810 | .814 | .826 | .818 | .823 | .823 | .821 |
| ball in my half in 6 s | .720 | .800 | .807 | .809 | .810 | .807 | .812 | .812 | .813 |
| ball moves, 1 s | .434 | .769 | .614 | .626 | .781 | .820 | .732 | .807 | .814 |
| other car moves, 1 s | .327 | .589 | .472 | .500 | .605 | .686 | .592 | .687 | .699 |
| ball moves, 10 s | .294 | .509 | .422 | .429 | .513 | .531 | .488 | .529 | .530 |
| kind in 3 s (lower is better) | 4.613 | 3.964 | 3.872 | 3.890 | 3.809 | 3.876 | 3.802 | 3.815 | 3.813 |
| kind in 10 s | 4.161 | 4.049 | 4.029 | 4.026 | 4.023 | 4.036 | 4.020 | 4.023 | 4.023 |

- On the big questions L, F and G are level within about .01, and L side by side with F or G knows at most .007 more than two L.
- L gets 84 to 88% of the way from N to F in F's own task, without having learned it. F gets about half of the way from N to L in where things are in a second.
- F's tokens can be worked out from L's by a linear map as well as from another F's (62% of the variance for both), L's from F's less well than from another L's (66 and 75%).
- So what F knows lies inside what L knows. It isn't because F's kinds were made from the thoughts of L_2: G comes out the same.

**How they play after the same PPO** (3M decisions, 128 games each against NN_2 at 3M, 3 N, 5 L, 4 F, 5 Z): over 28 measures together L and F lie no further apart than chance gives (20 in 100), L and N do (the smallest share possible, 1 in 56). Goals for and against a game: N 4.6 and 4.5, L 6.1 and 3.9, F 5.7 and 4.1, Z 6.1 and 3.9. On the same places the likeliest move is the same in about 56% for L and F as for two bots of a kind. Beyond the seed L and F lie 1.1 points apart before PPO and 0.7 after it, L and N 1.2 to 1.4. Tables: `same_play.md`, `same_knowledge.txt` in the lab's folder.

**Foreseeing plain positions instead of latents** (P, the same predictor, the later inputs as its target, two bots): after 3M of PPO +0.89 and +0.61 against N, and 1.77 (0.24) behind the five L bots, so less than half of the gain.

## A diffusion transformer as the predictor (Charlie, 30 Dec 2026)
> "i want to continue pushing on JEPA, i want the DiT future predictor, with multi horizons on my computer"
> "no i want further time periods on DiT because it can model uncertainties"

**Built:** `Agent(foresee="dit")`, class `Dit` in `model/foresee.py`. The predictor of L is one block with one answer. This one is a diffusion transformer: it gets the five tokens of the later moment mixed with noise and has to say what they were. La-JEPA predicts with one too, but **ours isn't built in like theirs**. In the paper (section 3.1) the network of the moves reads the World DiT's keys and values of the present in every layer, in play too, and only the future tokens are dropped. Ours is a head on top of the bot's last block that is thrown away after BC.
- Two blocks, as wide as the bot. In each the five tokens of the future look at each other and at the five of now, which stay as they are, then a feed-forward network of its own per entity.
- It looks 4, 15, 45, 90 and 150 decisions ahead (0.3, 1, 3, 6 and 10 s), L only 4, 8 and 15. For each row one of those is drawn that are there, so it costs one extra look at a later row, as L. The horizon and the amount of noise shift, scale and gate every block (adaLN-zero).
- Flow matching: z = level * x + (1 - level) * noise. The network names x and the error counts as that of the direction x - noise, so it's divided by (1 - level)^2, as in JiT (arXiv 2511.13720). The level's log odds have mean -0.8 and spread 0.8, so mostly noisy.
- A later moment counts only if every row until then is there and no goal or kick-off lies between. Of the lab's rows 99% go on for 0.3 s, 94% for 1 s, 83% for 3 s, 69% for 6 s and 55% for 10 s. Nothing is filled in, so it never foresees a goal, only how play goes on without one.
- It isn't told what the players press. So there is more than one future, which is what the noise is for. The target is that of L: a slow copy of the network, no gradient.
- `imagine()` turns noise into one possible future in 10 steps. A test has a moment with two possible futures: this one imagines one or the other, about equally often, and the same network without noise only knows their mean.
- `foresee="dit-plain"` is the same transformer without noise, just as far ahead. DiT against that one tells what the diffusion does. DiT against L changes the horizons and the size of the predictor as well. Up to 2 s ahead L's simple predictor got no better, and nothing further was tried with it.

**What a step costs** (64 wide, 2 blocks, lab core, four trainings side by side): normal 105 ms, L 213, both DiT kinds 271. So for the same time a bot with the DiT gets about 0.39 of the normal steps, L 0.49. Not measured on a graphics card yet.

**What it learns** (`jepa/lab/levels.py`): two futures that it imagines for the same moment differ by 0.31 at 0.3 s, 0.61 at 1 s, 0.90 at 3 s and 1.03 at 10 s (mean squared, two bots after 8,000 steps), about as much as each misses the real one. So it does know that more can happen further ahead.

**On Charlie's PC** (`remote/small_tests.py --dit`, job 044, two shards, RocketSim 2.2.1): equal time of BC, then 4M decisions of the same PPO. Three trainings of each kind, every bot against all of the other kind, 256 games a match. The error comes from how much the trainings differ.

| DiT, 0.3 to 10 s, against | 64x2 (0.48M weights) | 128x4 (3.2M weights) |
|---|---|---|
| normal BC | +0.80 (0.41) | +0.49 (0.59) |
| La-JEPA as before (L) | **-1.19 (0.31)** | **-2.20 (0.46)** |
| the same without diffusion | -0.32 (0.33) | -0.71 (0.41) |

So L stays ahead in the larger network, and the diffusion didn't help at either size. L against normal BC wasn't played at 128x4 in this job, both met only the DiT, which puts L about 2.7 ahead. Job 046 plays it directly. Loss on unseen games at 128x4 after equal time: L 2.8642 to 2.8775, DiT 2.8758 to 2.8825, without diffusion 2.8762 to 2.8793, normal 2.8899 to 2.9007.

A DiT step takes 49.8 ms there at 64x2, one without diffusion 49.0, L 45.5 and normal 27.9. At 128x4: 56.2, 54.3, 51.8 and 32.7. The whole job took 193 minutes.

**In the lab,** two trainings a kind, 8,000 steps of BC and 3M decisions of PPO, each against five L bots (128 games a match):

| BC with | Name | Goals a game against L |
|---|---|---|
| DiT, 0.3 to 10 s | DF | -2.11 (0.30), its bots -1.90 and -2.32 |
| the same without diffusion | EF | -1.24 (0.33), its bots -1.06 and -1.43 |
| DiT at L's distances, 0.27 to 1 s | D | -0.98 (0.36), its bots -0.71 and -1.26 |
| L's simple predictor up to 1 s, and a DiT for 3, 6 and 10 s at weight 0.3 (`Agent(foresee="latents", dream=(45, 90, 150))`, only in commit 81e3d0a, taken out again because it gained nothing) | X | -0.48 (0.37), four bots: -1.00, +0.17, -0.97 and -0.12 |
| the same without diffusion | Y | -0.25 (0.33), its bots -0.41 and -0.09 |

DF against EF directly -0.59, D against DF +0.79 (four matches of 256 games each). So the far distances cost something, and at no distance did the DiT beat the simple predictor. Beside the simple predictor (X, Y) it takes little away, but it adds nothing either: three of the four X bots and both Y bots are below the mean of L.

**What doesn't explain it:** before PPO DF is only 0.29 behind L (four matches of 128 games). Frozen after BC, DF, EF and D know as much as L about who goes back, challenges and scores and where everybody will be, D even a little more (`knows2.py`). So the gap comes up during PPO. **Not separated yet:** no presses told, two blocks instead of one, a layer norm between the bot's tokens and the predictor, and the amounts of noise. The thread "Check all networks for bugs" is testing those, and has found no bug in the code. Its fit over 17 lab trainings (30 Dec, 06:24 UTC), standard errors in brackets: the DiT's network -1.1 (0.4), the noise -0.4 (0.4), looking 10 s ahead instead of 1 s -0.6 (0.3), presses not told +0.4 (0.4). So several choices may cost something each and none alone explains the gap.

**The paper's own way** (T_0, same thread, one training): the noised later tokens, 0.3 to 10 s, go through the bot's own blocks beside the tokens of now, which never see them. After 3M decisions of PPO -2.55 against the five L bots, so no better than our head on top, and its BC loss on unseen rows was the highest too (2.754, DF 2.72, L 2.69).

## What explains it
- **Normal BC throws the state of the match away.** A small reader on the frozen tokens, 40 unseen games, area under the ROC curve (0.5 is guessing), mean of two bots:

| What happens next | N | untrained network | L | V | F | Z | trained for these questions |
|---|---|---|---|---|---|---|---|
| my car goes back, 4 s | 0.81 | 0.88 | 0.92 | 0.89 | 0.92 | 0.93 | 0.94 |
| the other goes back, 4 s | 0.77 | 0.86 | 0.91 | 0.88 | 0.91 | 0.92 | 0.94 |
| I challenge, 4 s | 0.76 | 0.77 | 0.83 | 0.81 | 0.82 | 0.83 | 0.84 |
| who scores, goal 5 to 10 s away | 0.70 | 0.73 | 0.80 | 0.82 | 0.81 | 0.83 | 0.83 |
| ball in my half in 6 s | 0.70 | 0.74 | 0.79 | 0.80 | 0.80 | 0.81 | 0.81 |

- **The critic profits first.** A new critic on the still trunk, unseen matches of the bots: log loss 0.563 (L_0) v 0.604 (N_0), 0.618 v 0.674 (pair 1).
- **Other repairs work too.** Preparing a finished N in its own games for 8 rounds (whole trunk learns who scores next, moves held by a KL) gives +0.3 to +0.6 at equal total time, with latents +0.6 to +1.1, the difference isn't significant. A critic with a network of its own (side test) gives +1.84 (0.17) and +0.80 (0.19) after the same 1.5M decisions, but -0.27 (0.20) at equal time (one pair), because it doubles the work of so small a bot. L is still ahead of it by +0.61 (0.19) at equal decisions.
- **Latents only during PPO don't help.** From a normal bot: weight 0.3 +0.59 and -0.22, weight 1 -0.93 and +0.01, weight 3 -1.66, weight 10 -4.98 (0.3 each). The prediction moves the policy through the shared trunk. The gradients don't fight (cosine +0.1 to +0.2).

