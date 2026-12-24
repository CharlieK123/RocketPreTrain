# Architecture and observation contract

Source of truth: `main.py`, `model/modules.py`, `model/transformer.py`, `model/observation.py`, `model/train.py`, `nexto_bc.py`. Earlier chat snippets had 92/94-dimensional flat state, 24/20 car vectors and different normalisation. They are obsolete; current model consumes the following five entities:

| Entity | Width | Feature groups |
|---|---:|---|
| self | 26 | canonical world position (3); agent-local linear velocity (3); local angular velocity (3); canonical world forward/up (6); boost (1); wheel contact, available flip, active jump, active dodge (4); local relative own/opp goal centres (6) |
| opponent | 22 | agent-local relative position (3) and relative linear velocity (3); opponent angular velocity (3), forward/up (6) expressed in self frame; boost (1); same 4 mechanics; demo bit (1), respawn fraction (1) |
| ball | 9 | local relative position (3), relative linear velocity (3), angular velocity (3) |
| environment | 7 | seconds remaining, overtime, ball touched, own score, enemy score, score difference, kickoff |
| boost pads | 170 | 34 x [is_big, remaining recharge fraction, agent-local relative xyz] in fixed pad-major order |

Total 234 features. Opponent physical and mechanical features zeroed while demoed, but demo/respawn remain. Self-demolished rows filtered in both replay BC (see loader) and new Nexto collector. No previous controls, no input history, no absolute opponent velocity token, no extra hidden-state estimates in model. Optional `include_flip_window=True` adds two features per car but was NOT used (would change encoder dimensions).

## Geometry
World is right-handed as exposed by RLGym; orange viewpoint canonicalises with 180-degree world z rotation `[-1,-1,+1]`, swaps cars/scores and reverses symmetric pad order; action controls are car-local and IDs need not change. Not a left/right mirror. Agent-local basis is rows [forward,right,up]. Local coords use dot products. To form relative geometry, subtract in physical units then rotate, then use single isotropic scale. Do not subtract differently normalised ball/car velocities or rotate anisotropically scaled positions. Self absolute position only is normalised per axis.

- `POS_DIV=[4096,6000,2044]`, `POS_SCALE=5120`, `VEL_SCALE=2300` uu/s and `ANG_SCALE=5.5` rad/s.
- Raw replay velocities stored x10 and angular velocities x1000; divide to physical units before building obs. Boost bytes /255 in replay; live boost /100. Goal centres [0, +/-5120, 321.3875]. Pad XY from RocketSim RLConst sorted by (y,x), z=0 deliberately as in training; recharge fractions 0=ready, 1=just depleted, 4s small and 10s big; 34-pad symmetry checked.
- Environment divide by [300,1,1,10,10,10,1]. Respawn timer /3 clipped. Scores not clipped. Live viewer has simplistic five-minute scoreboard, time starts at touch, sudden-death overtime, no airborne-ball extension after horn; check definition against replay clock and kickoff.
- `from_bc(batch)` uses named StateBatch views and Mechanics from reconstruction cache. `from_sim(agent,state,MatchContext)` uses RLGym Car properties directly. `make_rlgym_obs_builder` is adapter factory for PPO; requires caller-provided match context.
- Official RLGym boost coords differ slightly from RocketSim actual map e.g. (-940,3310) vs (-940,3308). Existing viewer/collector set `builder._sim_pad_order` using arena positions with 2.01uu max tolerance; older `ObservationBuilder._pad_order` default has 1uu threshold and may throw. Avoid changing pad feature coordinates in old checkpoints; remap timer indices only. Validate bijection and inversion.

### Orientation convention (resolved 2026-12-24)
Raw v2-15hz shards store the car basis as D R D with D = diag(1,1,-1): pitch and roll negated, yaw correct. Fix: fwd*[1,1,-1], right*[1,1,-1], up*[-1,-1,1]; positions, velocities and angular velocities are already correct. `bc_loader.fix_orientation` applies it once wherever raw rows are read (`iter_batches`, `prepare`, `make_batch`). `Reconstructor` expects corrected rows. The stored basis stays right-handed and orthonormal, so determinant and orthogonality checks cannot detect the flip; use wall poses and nose-vs-velocity. `observation.py` is deliberately unchanged because exact Nexto checkpoints pin its hash. Mechanics caches are now `*.aux-v2.npz` and prepared data gets a new signature folder, so pre-fix caches stay intact.

### Partial observability
Wheel contact, air/flip availability, active jump/dodge and pad state are approximated from replay; simulator values exact relative to API. Remaining flip window, jump elapsed, dodge elapsed/direction, double-jump and boost flags, powerslide are present in the aux reconstruction but not fed to current model. Untimed flips (falling off wall), flip resets, jump button edges, previous inputs, collisions, delayed packets and multiple actions within 67ms can be ambiguous. Don't add guessed features merely to increase dimension. Test causal history/previous action on exact data and replay-compatible feature ablations. Flip direction is not necessarily forward orientation or velocity. Earlier suggestion to disable input while flipping is untested and may eliminate real flip cancel/air controls; don't hard-code it.

## Policy network
`Model(action_space=279)` historically, or 90 for exact Nexto.
- Independent MLP per entity: input widths above -> hidden 256 -> latent 256. GELU. Two Linear layers. No weight sharing for self/opponent, no positional embeddings; each entity encoder supplies type identity. Stack [B,5,256].
- 8 pre-norm residual transformer blocks, width 256, 4 attention heads (64/head), FFN 1024 GELU, LayerNorm eps1e-6, batch_first MHA, no dropout by default. Attention across entities, not history.
- Multi-head attentive pooling: scores Linear(256,4), softmax over entity dimension N=5; values Linear(256,256) reshape [B,N,4,64]; einsum bnh,bnhd->bhd, concatenate heads -> [B,256]. Head MLP 256->512->n_actions, raw logits. Never add softmax before CE.
- Historical 279 model 7,049,755 params, 90 head removes (279-90)*(512+1)=96,957 parameters, ~6,952,798. Verify count against checkpoint. Critic not defined here; PPO will need a value head and rollout buffers. No need to change encoder to test output action space.

## Optimisation
Current replay training: AdamW lr3e-4 eps1e-5 weight_decay .01, gradient clip norm1, fused on CUDA, float32 high matmul precision, BF16 autocast if supported; FP32 log_softmax. No LR decay. Batch 2048 default. No compile default on Windows (previous Triton warning); `compile_model` optional. Precomputed observation memmaps read and split; tensor transfers once for flat obs. `loss = -(normalised_topk_probs * log_softmax(logits).gather(-1, ids)).sum(-1).mean()`. Logs cumulative train CE/top1. Top16 distribution is renormalised; tail not represented. No confidence weighting default. Soft mode may differ from hard top1 after merging repaired bins.
Exact Nexto uses same optimiser defaults, raw logits and hard CE, validation after each epoch, per-axis agreement and top5. Same observation packing FP16; training cast to FP32, autocast matmuls. `history.json` metrics are fractions, not percentages. Best chosen by validation loss, checkpoint per epoch with optimiser. No resume CLI currently; don't imply it exists.

Minimum achievable soft CE is target entropy H(q), since CE=H(q)+KL(q||p); sample of 101,660 normalised V4 targets gave H=1.0536 nats. At CE3.0, KL≈1.9464 on a comparable distribution. This is not a top16 overlap percentage nor a mechanical performance metric. For exact hard labels theoretical minimum 0 (but ambiguous/noisy student inputs may imply nonzero Bayes loss). Don't compare CE directly across action tables or target entropy.

## Future PPO
Preserve exact observations/API and output action parser. For discrete policy use categorical distribution over matching table, critic may share encoder or separate network (measure). User previously wrote custom PPO with multiprocessing, GAE-like advantage rollout, entropy/learning-rate schedules, EMA, observed LunarLander learning. No production integration with this transformer yet. Validate observation/action/rollout shape and logprob consistency, model eval vs train, no inadvertent stochastic layers, exact tick cadence. Test scratch vs BC initialisation using matched PPO budget and fixed evaluation. JEPA/SSL, recurrent history, larger transformer, distillation are future hypotheses, not prerequisites.
