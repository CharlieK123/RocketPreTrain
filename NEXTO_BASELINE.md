# Exact-label Nexto behavioural cloning

This experiment is independent of Backblaze, IDM, replay reconstruction, and the
279-action model. Existing checkpoints and prepared shards are untouched.

## Prerequisites

Use the existing RocketPreTrain Python 3.12 environment (CUDA PyTorch, NumPy,
zstandard, RocketSim 2.2.1, RLGym API 2.0.0 and RLGym Rocket League 2.0.1).
For teacher inference, use the **same locally working Nexto RLGym v2 adapter**
used by RocketIDM. The directory must be named `nexto` and contain
`agent.py`, `encoder.py` (with `encode_state_v2`), `nexto_obs.py` and
`nexto-model.pt`. It is not included or downloaded by this repository.
The CLI checks common local locations; pass `--nexto-dir` explicitly otherwise.

Run from the inner RocketPreTrain folder (the one containing main.py).

## 1. Smoke test, before committing to full collection

```powershell
python nexto_bc.py collect --nexto-dir "C:/path/to/nexto" --data data/nexto_smoke --samples 2000 --val-samples 200 --part-rows 2000 --workers 1
python nexto_bc.py train --data data/nexto_smoke --output checkpoints/nexto_smoke --epochs 1 --batch-size 256
python nexto_bc.py play --checkpoint checkpoints/nexto_smoke/best.pt --headless --self-play --steps 100
```

Collector preflight checks the actual teacher logits, table, live observations,
pad ordering, eight-tick stepping and exact controls in RocketSim, including a forced demolition. The tiny
training test only checks the pipeline; do not judge gameplay from it.

## 2. Full collection and training

```powershell
python nexto_bc.py collect --nexto-dir "C:/path/to/nexto" --samples 5000000 --val-samples 250000 --workers 4
python nexto_bc.py train --epochs 7
```

5 million **player-perspective rows** = 2.5 million two-player decision
intervals, plus 250,000 held-out player rows. Four CPU processes collect into
independent parts; no GPU required for this phase. Approximately 2.46 GB for
FP16 observations and uint8 labels. Completed parts are reused if the exact
same command is rerun; interrupted parts are regenerated. Each part starts
fresh matches with a distinct seed, and train/validation seeds are disjoint.
Collection uses Nexto's own beta=0.95 sampling to diversify self-play (no action
substitution); use `--beta 1 --data data/nexto_greedy` for deterministic teacher
actions, and pass the matching data directory to train. The actual selected ID
is recorded in both cases, never the IDM or an inferred action. Self-demo and
respawn intervals are excluded from supervision, but live opponents remain
in the dataset; audited controls are still required to match on every live
car tick.

Both current observations are built before teacher inference and stepping.
The student observations are the same live 26/22/9/7/170 feature builder used
at inference. Nexto itself still receives its native observations and previous
controller inputs; the student intentionally does not receive previous actions
or history, preserving the current architecture. Match clock/OT handling is a
simplified simulator scoreboard (no airborne-ball extension).

The same 7M-class architecture is initialized from scratch, with only its
output changed to 90 logits. Hard CE, AdamW 3e-4, batch 2048, BF16 on supported
CUDA GPUs. Full validation per epoch, per-control accuracy, top-1/top-5,
best validation-loss checkpoint and one checkpoint per epoch. No LR schedule,
matching the existing BC baseline. Greedy Nexto and near-greedy Nexto can differ
in target entropy. Exact labels do not imply the student sees all information
used by the expert or that self-play trajectories match human gameplay.

## 3. Watch the trained model

```powershell
python nexto_bc.py play --nexto-dir "C:/path/to/nexto"
python nexto_bc.py play --self-play
python nexto_bc.py play --self-play --sample
```

Default: CPU student versus greedy Nexto, student blue, 15 Hz, RLViser from
the existing RocketBC folder. Use `--student-team orange` to switch sides,
`--checkpoint checkpoints/nexto_exact/epoch_007.pt` to choose an epoch,
`--rlviser-dir "C:/path/to/RocketBC"` if needed, or `--headless --steps 900`
for a simulator-only run. The exact table is embedded in checkpoints and
validated against the teacher's table in teacher-vs-student mode.

## Verification

`python -m unittest -v test_nexto_bc` verifies exact observation/action
alignment on a mock simulator, part caching and shuffled batching.
The live Nexto weights and simulator are local prerequisites; run the smoke
test before the full collection.
