# Predicting the future beside the moves (La-JEPA), for PPO — 29 Dec 2026

**Question (Charlie):** does predicting future latent states, as in La-JEPA (arXiv 2611.08156), help the bot in PPO, for the same compute? The paper itself has no reinforcement learning in it, only imitation. Wanted from it is knowledge of the game: positioning, attack, defence, protecting the goal.

**Scope:** small bots of the lab (entity transformer 64 wide, 2 blocks, feed-forward networks of its own per entity, 0.48M weights), BC on the best quarter of 1,200 public games (2.57M rows), then PPO against itself with goals only, held near its start (KL). Whether it holds in a big network isn't known. Code: `model/foresee.py`, `remote/foresee_ppo.py`, tests in `remote/test_foresee.py`. Raw matches, scripts and bots: `/mnt/project-files/investigation/shared/jepa/` (lab only).

A score is goals per 5-minute game, networks alone at temperature 0.5, with the standard error of the games in brackets. The lab's fast simulator is RocketSim 2.1.1, so don't mix these scores with others.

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
Pairs 0 and 1 again, the same PPO without the tether from about 3.5M decisions on (`tether=0`), LNX against NNX, 256 games each:

| Decisions | Pair 0 | Pair 1 | Mean |
|---|---|---|---|
| 5M | +2.40 (0.20) | +2.79 (0.20) | +2.59 |
| 8M | +1.45 (0.19) | +2.92 (0.21) | +2.19 |
| 12M | +1.48 (0.20) | +2.28 (0.20) | +1.88 |
| 16M | +1.68 (0.20) | +1.40 (0.22) | +1.54 |
| 20M | +1.91 (0.20) | +1.04 (0.20) | +1.48 |

The same bots against one that stands still, NN_2 after 3M decisions, 128 games each (0.3):

| Decisions | LNX_0 | NNX_0 | LNX_1 | NNX_1 |
|---|---|---|---|---|
| 5M | +4.55 | +1.93 | +4.12 | +1.09 |
| 8M | +4.52 | +2.04 | +4.95 | +2.60 |
| 12M | +4.49 | +2.77 | +5.41 | +3.98 |
| 16M | +5.02 | +3.77 | +5.85 | +4.89 |
| 20M | +5.47 | +4.45 | +5.45 | +4.89 |

The lead shrinks in the mean but is still 1.5 goals at 20M. The pairs disagree: in pair 1 it falls clearly, in pair 0 it has been level since 8M. The normal bot needs 20M (pair 0) and 12M (pair 1) decisions for what L plays at 5M, so it looks like a head start. Whether it ends at zero isn't known, the runs go on to 32M.

### The other kinds after 3M decisions (256 games each)
| Match | Pair 0 | Pair 1 | Pair 3 | Mean | Error by the pairs |
|---|---|---|---|---|---|
| L v N | +1.55 (0.19) | +2.17 (0.19) | +1.67 (0.19) | +1.80 | 0.19 |
| V v N | +1.79 (0.18) | +1.40 (0.17) | | +1.59 | |
| F v N | +2.31 (0.19) | +1.92 (0.18) | | +2.11 | |
| V v L | +0.52 (0.19) | -0.82 (0.20) | | -0.15 | |
| F v L | +0.65 (0.19) | -0.79 (0.20) | | -0.07 | |
| Z v L | +0.73 (0.19) | +0.78 (0.22) | -0.20 (0.20) | +0.44 | 0.32 |
| W v L | +0.15 (0.20) | -0.52 (0.20) | +0.27 (0.21) | -0.03 | 0.25 |
| Z v W | +0.57 (0.21) | +1.11 (0.19) | -0.65 (0.17) | +0.34 | 0.52 |

Every kind of looking ahead in BC beats normal BC after PPO, in every pair played. Which kind is best isn't known: two trainings of the same kind differ by 0.5 or more. After two pairs Z looked better than L and the kinds of situation looked like the reason, the third pair took both back. Pairs 4 and 5 of Z v L are in training, and Z counts as better only if the mean of all five is above 2.8 of its standard errors (settled before they were played). Z's and F's kinds need a finished L bot as the teacher, which isn't in their time.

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

