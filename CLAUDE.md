# RocketPreTrain — engineering handover

Start here. Read **[Current state](docs/handoff/CURRENT_STATE.md)** and **[Roadmap](docs/handoff/ROADMAP.md)** before proposing changes. The other documents are a technical reference, not instructions to rerun old experiments.

## Mission
Build a strong 1v1 Rocket League agent: use behavioural cloning (BC) to initialise a competent policy, then fine-tune using self-play PPO in RocketSim/RLGym v2. The end metric is closed-loop gameplay and accelerated PPO learning, not imitation accuracy alone. User (Charlie) is comfortable writing ML code and wants direct, technically rigorous feedback; challenge bad assumptions and don't write needless abstractions. Explain decisions and limitations. User often wants to implement the model/training logic personally when asking questions; distinguish explanation requests from implementation requests.

## Latest finding — 24 Dec 2026
- exact Nexto labels + native 90-action set + live observations: 5M training and 250k validation perspective rows, collected successfully. Epoch 1 qualitatively dominated earlier IDM-labelled BC bots despite much less training exposure. Epoch 3 checkpoint has been requested for viewing; no E3 performance numbers supplied. This is not a controlled win-rate measurement or proof of the IDM as sole cause.
- Prior V2/V4 human replay policies were weak in closed loop even after 7 epochs on ~38.8M perspective rows. V4 higher top1 agreement did not translate into an observed gameplay improvement.
- **Confirmed 24 Dec 2026:** all V2/V4 human BC runs were trained with car pitch and roll flipped. Fixed in `bc_loader.fix_orientation`. V4 retrained for 1 epoch on the fixed data beat the old V4 epoch 1 in 29 of 32 simulated games, but still lost 24 of 32 to exact Nexto BC epoch 1. See CURRENT_STATE.
- Do **not** launch a bigger IDM training or relabel the full dataset before controlled ablations. Test exact Nexto targets mapped to 279 actions, audit replay/sim feature parity, then compare exact vs inferred labels on matched states. Preserve the strong exact baseline.

## Non-negotiable invariants
- Simulation 120 Hz; decision interval 8 ticks (15 Hz, ~66.67 ms). Same action at all eight ticks, no RLBOT delay. Labels must refer to s_t -> s_(t+1); do not silently shift timeline or leak future observations. Future states are legitimate for offline IDM/label repair only.
- Observations: five entities (26,22,9,7,170), 234 total floats, team-canonicalised to attack +y. One shared builder for BC and live use. Native simulator access does not imply replay parity; validate every feature. See architecture and dataset docs.
- A 279-bin table is hash-pinned by IDM checkpoints. Nexto's original 90-bin table is embedded in exact BC checkpoints. Never assume equal class IDs or reorder either table; map exact controller vectors and assert uniqueness. Controller order throttle, steer, pitch, yaw, roll, jump, boost, handbrake.
- Never overwrite checkpoints, raw shards, committed B2 objects or prepared cache silently. New configs/obs must have new cache signatures/run prefixes. Verify hashes, manifests, splits and checkpoint loading. Keep ignored local data and credentials out of Git.
- Before spending GPU hours: real end-to-end smoke test on tiny data, check failure paths, record immediate actionable tracebacks, check finite loss/shape, checkpoint save/resume and artifact destination. Don't claim a real simulator test ran if it was mocked. Validate disk space and time with measured throughput. Do not shut down a paid Colab runtime before reports/checkpoints are verified remotely.
- Train/validation split by whole games (not neighbouring rows); use held-out rollouts; compare mechanics and dynamics against the teacher on common seeds, not just goal count. Baselines and controls must be matched. Logged BC train accuracy is agreement with noisy labels, not human controller accuracy.

## Repo map and entries
- `main.py`, `model/{modules,transformer,observation,train}.py`: shared 7M-class BC transformer, defaults to 279 logits; `Model(action_space=90)` for exact Nexto.
- `bc_loader.py`: 70-column replay state views, causal reconstruction, validity/filtering, jump-edge label repair.
- `loader.py`: B2 downloads, precompute FP16 observation blocks, mmap training batches. `v4_targets.py`: V4 targets overlay on unchanged V2 observations.
- `nexto_bc.py`: exact Nexto collector/trainer/renderer; see `NEXTO_BASELINE.md`, `test_nexto_bc.py`.
- Sibling repos: [RocketIDM](https://github.com/CharlieK123/RocketIDM) (IDM source, simulation adapter), [RocketBC](https://github.com/CharlieK123/RocketBC) (legacy visualiser and IDM rollout tools).
- Local Windows project paths and commands: [Operations](docs/handoff/OPERATIONS.md). B2 object names and raw schema: [Dataset](docs/handoff/DATASET.md).
- [Architecture](docs/handoff/ARCHITECTURE.md), [IDM history](docs/handoff/IDM_HISTORY.md), [Experiments](docs/handoff/EXPERIMENTS.md), [Evidence index](docs/handoff/EVIDENCE.md), [The move into RLGym](docs/handoff/RLGYM.md), [Are the networks and their code right](docs/handoff/NETWORK_AUDIT.md).

## Handover workflow
1. Read current code and actual local manifests/logs (do not assume every historical path is present). Reconcile documentation with source/checkpoint artifact versions.
2. Present a brief experimental plan/decision to Charlie before expensive work. Use smallest test that can falsify the hypothesis. Preserve old baselines and report uncertainty.
3. Record results with run ID, data/table/obs hashes, held-out split, exact commands, metrics, failures and limitations in docs, not just chat. Update CURRENT_STATE and ROADMAP after material changes.

Compact context by preserving the research question, exact baseline, known uncertainties, artifact paths, test results and unresolved regressions. Never compact away a failed result or turn an untested assumption into a fact.
