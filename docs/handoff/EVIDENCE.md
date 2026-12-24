# Evidence & handover provenance

This documentation is a distilled engineering handover compiled 2026-12-24 from the project conversation, current GitHub source and prior local experiment artifacts. It does not contain all chat messages or passwords/API keys. Historical numbers are retained to avoid repeating failed work, not assumed current verified ground truth.

## Source-verified code
- RocketPreTrain main snapshot before docs: `a08369aacc89e7724138edb55196b82d4d9836a4` (demo fix). Prior exact baseline `428758ae8c78967d221d65573a69869ef05bfa70`; error reporting fix `2bbe3cb85d17cd2c43a36f50d66651f65110fefe`; V4 overlay baseline `bfa38163abf92112b4ed01e98e87f75fed621fa2`. Verified source for model, loader, v4_targets, bc_loader, nexto_bc at current main. `NEXTO_BASELINE.md` existing code-specific runbook.
- [RocketIDM](https://github.com/CharlieK123/RocketIDM) Gemini audited commit `0c3db0a860960f9d13db11818081e87cfce86adc`; historical repo docs README, AGENTS.md, BC_READINESS_AUDIT.md, ACTION_ACCURACY.md, TRAJECTORY_DIAGNOSTICS.md. Existing adapter interface from simulation.py; production_b2/label_shards.py contains writer layout. Repo current source may have changed.
- [RocketBC](https://github.com/CharlieK123/RocketBC), prior viewer fix `0f3b5a4d9175f1cdd3de9960461e2367eaab0360`; play_pretrain.py, view_expert_rollout.py, check_action_fidelity.py, idm_io.py. Verify local branch before relying.
- RocketSim upstream [Car.cpp](https://github.com/ZealanL/RocketSim/blob/main/src/Sim/Car/Car.cpp) early post-tick return when demolished (lastControls stale); [RLGym engine](https://github.com/RLGym/rlgym/blob/main/rlgym/rocket_league/sim/rocketsim_engine.py) sets requested controls each tick without RLBOT delay when configured. User's real forced-demo preflight succeeded. Source links are upstream main; installed pin may differ, inspect package as necessary.
- [Nexto checkpoint upstream](https://github.com/Rolv-Arild/Necto/tree/master/rlbot-support/Nexto); use already-working local RLGym v2 adapter, not stock RLBot alone.
- [OpenAI VPT paper](https://arxiv.org/abs/2206.11795) conceptual IDM precedent, not proof of this pipeline's accuracy.
- [chrisrca replay dataset](https://huggingface.co/datasets/chrisrca/rocket-league-replays) used for partial supervision; rank folders/pagination/revision may change.

## Historical timing audit artifacts (not committed here)
Original methodology and numeric reports from V2 GC shard0 timing feasibility study: methodology.txt, production.txt, boost_check.txt, retimed.txt, wider.txt, README_idm.txt. Relevant measured metrics distilled in IDM_HISTORY.md. Further original scripts (idm_check.py, check_sequences.py, boost_verify.py, wider.py, retime.py, timing_audit.py) and CSV/ZIP outputs existed in prior ChatGPT working session; retrieve from user if needed. Raw reports are not controller truth.

## Historical notebook inventory (not committed here)
The following original generated notebooks were available in the prior ChatGPT working session. Ask Charlie for the notebook copy or consult B2 manifests. These are historical copies, not necessarily the user-patched Colab versions. Some original runs required manual fixes (HF tokens/rank traversal, B2 immutable prefixes, duplicated RocketSim init, budget scheduling, runtime persistence). Read before execution, verify secrets names, actual B2 paths and revision, and never rerun a large job unintentionally. Original notebook contents are not included in this Git handover.

| Notebook | Purpose |
|---|---|
| RocketIDM_V3_Colab.ipynb | V3 training and benchmarks |
| RocketIDM_Human_Benchmark_Colab.ipynb | Real replay sample benchmark against V2/V3 |
| RocketIDM_V4_Part2_Human_Alignment_Colab.ipynb | Native-field timing alignment and partial label extraction |
| RocketIDM_V4_Part3_Human_Adaptation_Colab.ipynb | Mixed vs synthetic control fine-tune and metrics |
| RocketIDM_V41_AllInOne_Colab.ipynb | Historical large-capacity budgeted V4.1 attempt |
| RocketIDM_V42_Continuation_Colab.ipynb | Historical larger-model continuation |
| RocketIDM_V4_Relabel_10_Shards_Colab.ipynb | V4 pilot ten-shard relabel code, actual label scope verified by user; consult B2 marker for authoritative completion |

Not included: the notebook and audit-report files themselves, raw text chat export, actual Windows checkpoints/data, original Nexto teacher package, B2/HF secrets, unverified final large IDM run outputs, and any other notebook versions not present in workspace. Use B2 artifact manifests for authoritative registered metrics and exact versions. Part1 extraction report details are captured in IDM_HISTORY, but its original notebook was not among the available local notebook files. Collect current user-side results before updating conclusions.
