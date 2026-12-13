# Multi-policy DuoAttention gates (7B LLaVA-OneVision)

Branch `exp/multipolicy-gates` (worktree `/Users/parker/tinyML-final-project-multipolicy`).
Code: `mlx_vlm/mlx_vlm/models/qwen2/duoattention/multipolicy.py` (policies, attention
kernel, gates, hard assignment), `videoqa/train_gates_multipolicy.py` (training),
`videoqa/assign_multipolicy.py` (hard assignment, C swap, sparsity -> budget),
`videoqa/inference.py` / `textqa/inference.py` (`--assignment`), `scripts/multipolicy_runner.py`
(queue), `results/multipolicy/make_figures.py` (figures and tables, CPU only),
`videoqa/multipolicy_heads.py` (head analysis), `videoqa/inference_efficiency.py`
(measured latency / memory). Tests: `tests/test_multipolicy.py`.

## Design

**Policies** (per KV head; a policy is `(kind, W, grouping)`, written `R`, `S256`, `C256:frame`):

- `R`: full attention.
- `S(W)`: 64 sink tokens + the W most recent tokens.
- `C(W, g)`: S(W) plus one compensation token per segment. Its key is the mean of the
  segment's post-RoPE keys, its value is the mean of its values, and its logit gets
  +ln(n), where n is the number of tokens averaged. With post-RoPE means, q·k̄ is exactly
  the mean of the n logits, so the token carries the softmax mass of n tokens at that mean
  logit. That is exact when the logits inside the segment are equal and a Jensen lower
  bound otherwise. (Test: `test_log_bias_equals_attending_all_tokens`.)
- Groupings are defined by density, so a policy means the same thing at 16 and 64 frames:
  `global` (1 segment, Razor-style), `4frames`, `frame`, and the non-temporal control
  `strided16` (segment j = frames j, j+16, ...). Text-only prompts use complete 196-token
  blocks after the sinks as "frames".
- Visibility: a query sees a segment's token only once the segment is complete (its last
  token comes before the query). Simplifications:
  - The summary covers the whole segment, even where part of it is still in the query's
    recent window, so those tokens are counted twice.
  - Sink tokens are excluded from segments. With about 14 prompt tokens before the video,
    frame 0 loses about 50 of its tokens to the sinks; n counts what is actually averaged.
  - At decode time the compensation tokens are fixed after prefill.

**KV cost per head** (actual tokens; R ≈ 12,620 at 64 frames):

| policy | 16 frames | 32 frames | 64 frames |
|---|---|---|---|
| R | 3,212 | 6,348 | 12,620 |
| S256 | 320 | 320 | 320 |
| C256:global | 321 | 321 | 321 |
| C256:4frames | 324 | 328 | 336 |
| C256:frame | 336 | 352 | 384 |

**S and C cost nearly the same KV.** At B = 0.25 each R head costs about 40 S/C heads, so
the budget decides R vs non-R. The learned S-vs-C choice is effectively a free quality
choice: Exp1 is really "R vs C" wherever C helps. Every assignment json and summary
therefore reports the S/C/R counts (`type_counts`), and the head analysis reports each
head's margin p(C) − p(S): heads with |margin| > 0.5 clearly prefer one; heads with
|margin| < 0.1 are indifferent.

**Gate (hierarchical; user change, replacing the flat softmax over policies).** Per KV head:

- A type gate over the head types present: `p_type = softmax(z_type / τ)` over {R, S, C}.
- For every type with more than one option, a parameter gate: `p_param|t = softmax(z_t / τ)`.
  In Exp2 these are S's windows, and C's (W × granularity) set.
- Branch weight = `p_type(t) · p_param(o | t)`. Output = Σ weight · O_branch.
- A type with a single option has no parameter gate. "C with fixed granularity" is
  therefore just a policy list with one C entry, e.g. Exp1.
- The options per type are simply the policies of that kind in the list.
  `GateSpec` (multipolicy.py) builds both levels from it.

**Attention in training.** R uses fused causal SDPA. All S/C branches share the sink and
recent keys, so they run in one blockwise pass (`mixed_local_attention`, block 512):

- one score matrix over sink + recent(max W) + compensation keys;
- one exp against a shared, stop-gradient row max;
- a per-branch normaliser Z_i;
- the mix weights w_i / Z_i folded in before the value products: one per distinct W,
  plus one for the compensation tokens.

No dense L×L masks; `mx.checkpoint` per layer.

**Loss.** `distill + λ · E[KV fraction] + λ2 · E[non-R cost / cost_S256]`:

- `distill` is the existing hidden-state MSE on the answer tokens (loss.py).
- `E[KV fraction]` = mean over the 112 KV heads of Σ_i w_i cost_i / cost_R, with costs at
  64 frames. That is the brief's Σ_h normalisation divided by 112, so λ here equals
  112 · λ_Σh. It is also directly comparable to the old L1 on mean(gate), which ≈ the
  fraction of R heads.
- λ = 0.5, the value of the warm-start 7B runs (text `7b_lam0.5`, video
  `7b_vnbench_f32_lam0.5`). Under it the old video run settled at mean gate ≈ 0.62. The
  extra non-R options lower the distillation cost of leaving R, so the R share should fall
  into the 25–50% target. Hard assignment then ranks heads by p_R under the budget anyway.
- λ2 = 0 (optional flag `--reg2-weight`). It was briefly on, then reverted by the user:
  the objective is the true accuracy-vs-memory trade-off with actual KV token costs.
- τ goes linearly from 1.0 to 0.1 over the run, on both gate levels, and is logged every step.

**Init.** Warm start for both exp1 and duo_retrain from the element-wise mean of the 7B
text gates (`runs/7b_lam0.5`) and video gates (`runs/7b_vnbench_f32_lam0.5`):

- The mean is saved in `results/multipolicy/init_gates_mean_text_video.npy`.
- Both inputs are (28, 4), in the original head order: train.py's gated_forward refuses
  reordered heads. The two gate sets correlate at r = 0.72.
- p_R = clip(mean, 0.05, 0.95). S and C split the rest equally; C's options are uniform.

**Data.** Alternating video and text samples, 50/50 (text:video = 1:1 by step):

- even steps: VNBench train-split needle videos at 16 frames, from the existing
  `videoqa/train_gates.py` generator. That is 16 × 196 + 1 video tokens plus about 90
  text tokens, roughly 3.2k tokens in total.
- odd steps: text multi-passkey samples from `duoattention/data.py`:
  - 10 passkeys of 32 words each. Prompts, needles and Q/A add about 1.5k tokens to the
    haystack, and the about 770 Q/A tokens are distilled.
  - The haystack range is `--text-context-min 1024 --text-context-max 6144`, which gives
    20 lengths from 2,582 to 5,860 total tokens (mean 4.8k), cycled.
  - The old default (1024–4096) gave 2.6k–3.8k (mean 3.5k). The range 2048–8192 would
    give 3.6k–7.9k (mean 6.3k), heavier than the video samples.

The VNBench split is by haystack: train uses the MSRVTT and ActivityNet haystacks (100
haystacks, 900 questions); test uses the NExT-QA haystacks (50). The training script
asserts the two are disjoint at start-up.

**Hard assignment at budget B** (`videoqa.assign_multipolicy`), with actual per-head KV
tokens (S = 320, C256:frame = 384, R ≈ 12.6k at 64 frames):

- **Ranking.** `probs.json` stores `log_w_tau1`, the log branch weights from the logits at
  τ = 1. Each head's R score is log w_R − logsumexp(log w_non-R) (= z_R − logsumexp(z_S, z_C)).
  - This score is tie-free. Saturated float32 probabilities at τ = 0.1 tie at exactly 1.0,
    and ties would otherwise be broken by layer index (a reviewer blocker, fixed and
    tested). The ranking of R against the rest also doesn't depend on τ.
  - The step-50 snapshot and the drift logging use the same score.
1. R goes to the top heads while total KV ≤ B · full KV.
2. Each other head takes the argmax over its non-R types (summed branch weight).
3. If that type has options, it takes the argmax over its options.
4. It raises if even the all-local floor is over budget.

Both gate levels (`p_type` and `p_param` at τ_end, and `log_w_tau1`) are saved in the json.

- `--allowed` restricts to a policy subset, renormalising FLAT over the allowed branches'
  product weights p_type · p_param.
- `--swap-c g` rewrites an assignment so every C head uses grouping g (no retraining).
- `--frames N --r-heads-from J` is for the length sweep. It keeps the SAME R heads as the
  64-frame assignment J (a fixed head count) at N frames and records the resulting KV
  fraction; B is not recomputed per length.
- Margins p(C) − p(S) and "indifferent" (|margin| < 0.1) are computed at τ = 1 from the
  logits for every run, so they are comparable.

**Nested question subsets** (`videoqa/subsets.py`). `--subset 60` keeps the original
draw: 20 per retrieval task, the same ids as before.

- `--subset 100` = those 60 + 40 more (34/33/33 per task).
- `--subset 150` = all 150 retrieval questions.
- Extension runs answer only the new ids: `--subset 100 --exclude-subset 60` (tag
  `_ext100`), then `--subset 150 --exclude-subset 100` (tag `_ext150`).
- `make_figures.py` merges base + extension files by id into 100- and 150-question
  tables, with paired McNemar vs full on the same ids. It merges only when the ids are
  disjoint and together equal the nested subset, and every row has the same assignment
  sha, model and frames; otherwise it skips or raises.

**Training logging (log only).**

- Every step: distill, mem, the gate gradient norms (type logits and parameter-gate
  logits separately) and the mean type entropy at τ = 1, in `log.txt` and
  `health_trace.jsonl`.
- After steps 20/50/100/150: raw gate logits plus the B=0.25 hard assignment (R set and
  per-head policy; τ-independent) in `snapshots/step<N>.{safetensors,json}`.
- Step-20 health check (`health_step20.json`; the runner logs `HEALTH OK` or
  `HEALTH UNHEALTHY`). It covers:
  - NaN/inf;
  - the distill trend (skipped with a note on resumed runs);
  - the fraction of heads with max type prob > 0.99;
  - R-set Jaccard;
  - the S/C/D logit separation.
- At the end, `convergence.json`:
  - R-set Jaccard and the non-R type-change fraction between consecutive snapshots;
  - gradient-norm and entropy trends over the last 50 steps.

**Schedule (decided).**

- 150 steps at 16 frames for every training: duo_retrain, exp1_4types and the 3-type
  fallback. At 32 frames a step took ~130 s.
- 7B at 16 frames: ~62 s per video step, ~108 s per text step (5.8k tokens), peak 8.8 GiB.

**Fallback.**

- At Sat 02:00, if `D_READY` is absent, the runner moves the commented "FALLBACK 3-type
  core" block to the head of the queue.
- The runner writes `D_READY` itself the first time it sees an `exp1_4types` line.

**Run safety.** Each run stores a config hash in `config.json` and in the checkpoint
metadata. The hash covers policies, steps, frames, lr, λ, λ2, the τ schedule, seed, the
text-length args, the model, and the init file's bytes.

- Resuming with a different config is refused.
- A finished run with the same hash is skipped; with a different hash it is refused.
- On resume, the gate history is truncated to the checkpoint step.

**Confirmed simplifications.**

- Text-only prompts drop the trailing partial 196-token block.
- Compensation tokens are frozen after prefill, so decode never updates them.
- A segment's summary covers the whole segment even where part of it is still inside the
  query's recent window.

**Eval.**

- `videoqa/inference.py --assignment J` simulates the per-head policies with the same
  kernel during a single-pass prefill (no cache; the answer is read from the last
  position). KV is analytic: `kv_tokens`, `kv_fraction`, `kv_bytes` and `kv_per_policy`
  per row.
- `--subset 60` selects 20 fixed seeded questions per retrieval task (try 0). These are
  ids of `results/vnbench/videog_v1_7b_full_f64.jsonl`, the full-attention reference
  (0.850 on the subset), which is not rerun.
- `textqa/inference.py --assignment J` does NIAH generation with a per-layer cache: the
  prefill stores the full KV plus the compensation tokens, and each decode step applies
  dense per-policy masks.
- **C in accuracy runs is simulated.** Accuracy runs simulate C with masks over a full
  cache (single-pass prefill), and their KV is analytic.
- **A real bounded cache exists for efficiency** (`multipolicy_forward(...,
  cache=[{"bounded": True}, ...])`, commit 0d9e7e7). After prefill:
  - R heads keep every token;
  - S/C heads keep the sinks plus their last W − 1 tokens;
  - C heads also get their F summaries (K, V, ln n bias), appended once.

  Decode then runs fused SDPA per policy group. A test checks that its hidden states
  match the mask simulation over prefill + decode, and that its bytes equal the analytic
  count. `videoqa/inference_efficiency.py` measures:
  - full attention (native cache);
  - DuoAttention (`--duo-assignment`, the native DuoKVCache; R/S256 only);
  - any assignment (`--assignment`, the bounded cache; single-pass prefill only).
- **KV byte convention.** Analytic KV (`kv_tokens`) counts an S/C head as sink + W:
  the window a decode step attends, including the current token. The bounded cache
  holds sink + W − 1 between steps. R heads grow with every decoded token, so the
  efficiency rows report KV after prefill and after decode, each measured and analytic.
- **Peak memory comparisons.** The bounded cache prefills in a single pass, because the
  summaries need complete segments. Its peak is therefore comparable only with full /
  DuoAttention single-pass rows (`prefill = single pass`), not with chunked prefill.
- **Known simplification.** Tokens decoded at positions below 64 never become sinks.
  Irrelevant here: every prompt is longer than 64 tokens.
- **Eval resume safety.** Every result row stores `run_sig`, a hash of the eval
  arguments, the model and the assignment/gates file bytes. Resuming into a file with
  any other signature (or legacy rows without one) is refused. The runner never skips
  an eval by counting rows; the eval itself returns at once when all questions are done
  with the same signature.
- Old DuoAttention results are put on the same axis with
  `python -m videoqa.assign_multipolicy --sparsity-to-budget 0.75 0.5` (actual token
  counts). For example, s0.75 gives B = 0.269 and s0.5 gives B = 0.513 at 64 frames.
  New runs at B = 0.25 therefore use about 7% less KV than old s0.75.

**Validity checks built in:**

- **Init-only baseline** (`init_meangates`):
  - Same hardening (R+S, B = 0.25) applied to the untrained mean gates
    (`assign_multipolicy --from-init`). This separates the effect of training from the
    effect of averaging the two old gate sets.
  - The mean gates have 22 heads tied at p_R = 0.95 after clipping. All 22 fall inside
    the 25 R heads at B = 0.25, so the ties don't matter.
- **Init drift.** Every 10 steps the training log records:
  - the mean |Δp_R| from init (τ = 1, i.e. pure logit change);
  - how many heads entered or left the B = 0.25 R set versus init.
- **S/C stability.**
  - Probs are also saved after step 50 (`probs_step50.json`).
  - Each assignment json has `stability`: S↔C flips and R changes between the step-50
    and final assignments at the same budget.
  - Each json also has `margin_C_minus_S` per head. Heads with |margin| < 0.1 count as
    indifferent: an x in Fig. 3, and counted in `tables.md`.

## Experiments

| run | policies | learned |
|---|---|---|
| `exp1_3types` | `R,S256,C256:frame` | type gate only |
| `duo_retrain` | `R,S256` | type gate (R vs S): the fair DuoAttention baseline, same data, steps, init and λ |
| `exp2` (not queued) | `R,S128,S256,S512,C128:global,C128:4frames,C128:frame,C256:global,C256:4frames,C256:frame` | type gate + S window gate (3) + C (W × granularity) gate (6): 10 branches |
| `exp1_4types` | `R,S256,C256:frame,D256:k4` | type gate over R/S/C/D (head type D, below) |
| `exp2_4types` (not queued) | `R,S128,S256,S512,C128:global,C128:frame,C256:global,C256:frame,D128:k1,D128:k4,D256:k1,D256:k4` | type gate over R/S/C/D + S window (3), C (W × {global, frame}) (4) and D (W × k_f) (4) gates: 12 branches |

Presets live in `multipolicy.py` (`EXP1_POLICIES`, `DUO_POLICIES`, `EXP2_POLICIES`,
`FLAT5_POLICIES`), and `--policies` also takes an explicit list.

**Head type D, `D(W, k_f)`** (redundancy-aware sparse retrieval; details and the exact rules
in the `multipolicy.py` docstring):

- **What it keeps.** S(W) plus k_f **exact** tokens per video frame per KV head. Their true
  post-RoPE K/V are added as extra keys with no logit bias. Cost per head: 64 + W + k_f·F
  (64 + 256 + 4·64 = 576 tokens for `D256:k4` at 64 frames).
- **Selection** (frames t ≥ 1), per KV head: the k_f patches with the highest novelty
  1 − cos(k̃[t, p], k̃[t−1, p]).
  - k̃ is the head's pre-RoPE key. Both k̃[t] and k̃[t−1] are centred by the head's prefix
    mean over the frame tokens of frames 0..t (a cumsum over frames). Qwen2's k_proj bias
    would otherwise push the cosines towards 1.
  - Selection is strictly causal: frame t's choice depends only on frames 0..t, as an
    eviction-time cache policy's would.
  - There is no gradient through the selection.
- **Frame 0** takes k_f patches evenly spaced on the 14×14 grid (k=1: the centre; k=4: the
  quadrant centres), skipping sinks and taking the next grid points when too few remain.
- **Visibility.** A selected token j is visible to query i iff j ≥ 64, i − j ≥ W (it has left
  that head's window, so no key counts twice) and j's frame is complete. That last
  condition is implied for W ≥ 196.
  - The masks are per head and per (query block × extra tokens), never L×L.
  - Text is never a candidate, so on text-only prompts D ≡ S(W) (NIAH, and KV accounting
    with `video=False`).
- **Selection is pluggable** (`D_SELECTORS`). The eval-only controls are `D256:k4:random`
  (seeded per layer, head and frame), `D256:k4:reversed` (the least novel) and
  `D256:k4:uniform` (the frame-0 grid in every frame). The sim variant `D256:k4:kv` uses
  0.5·cos_K + 0.5·cos_V.
- **Matched-budget C controls** (eval only):
  - `C256:quad`: 4 summaries per frame, one per 7×7 quadrant. Same tokens as `D256:k4`.
  - `C256:frame`: same tokens as `D256:k1`.
- **Swaps on the same heads** (`assign_multipolicy`, `swap` jobs):
  - `--swap-d-select random|reversed|uniform`;
  - `--swap D256:k4=C256:quad`;
  - `--swap C256:frame=D256:k1`;
  - `--swap D256:k4=D256:k1`.
- **Memory** (one 7B-shaped layer, 28/4 heads, CPU, L = 3.5k at 16 frames, measured):

  | | train (soft, value_and_grad) | eval (hard) |
  |---|---|---|
  | exp1 | 1286 MiB | 660 MiB |
  | exp1_4types (+64 extra keys) | 1353 MiB | 624 MiB |
- **Regression.** R/S/C are bit-identical to 8ac63c9 (`tests/rsc_golden.py`, compared with
  `np.array_equal`).

**Stretch 2 (variable W)** only needs a policy list, e.g. `--policies exp2`, or
`R,S128,S512,C128:frame`. The kernel already handles distinct windows, and the parameter
gates are built automatically. Because the window cost gaps are only 1–4% of R, consider
`--reg2-weight` (cost relative to S256) for exp2, so the parameter gates do not drift to
the largest W.

**Stretch 1 (per-modality gates)**:

- Add a second gate tensor (a second `GateSpec` params dict).
- In `multipolicy_attention`, pick the weights per query by token type (video vs text),
  so the weights become (B, Hkv, 1, L, P) instead of (Hkv, P). `mixed_local_attention`
  only needs that broadcast.
- Pass `is_visual = ids == video_token_index` down, as the comp spec is passed today.

## Commands

All from the worktree root:

```
export PYTHONPATH=$PWD/mlx_vlm HF_HUB_OFFLINE=1
PY=/Users/parker/tinyML-final-project/mlx_vlm/.venv/bin/python
MODEL=$HOME/models/llava-onevision-qwen2-7b-ov-4bit
INIT=results/multipolicy/init_gates_mean_text_video.npy
```

- Unit tests (CPU): `$PY -m pytest -q tests/test_multipolicy.py`
- 0.5B smoke test + 7B step-time benchmark (each waits for a free GPU):
  `bash scripts/bench_multipolicy.sh` (logs in `results/multipolicy/bench/`)
- One training run by hand:
  `nice -n 10 $PY -u -m videoqa.train_gates_multipolicy --policies exp1 --run-name exp1_3types --model $MODEL --init-gates $INIT --steps 100 --frames 16 --reg-weight 0.5 --lr 0.1`.
  Add `--resume` to continue from `results/multipolicy/<run>/checkpoint.safetensors`
  (saved every 5 steps).
- Assignment:
  `$PY -m videoqa.assign_multipolicy results/multipolicy/exp1_3types --budget 0.25 [--frames 32] [--allowed R,S256]`
- C swap:
  `$PY -m videoqa.assign_multipolicy results/multipolicy/exp1_3types/assign_B0.25.json --swap-c global`
- VNBench eval:
  `$PY -u -m videoqa.inference --dataset vnbench --model $MODEL --name mp_exp1_3types_B0.25 --subset 60 --assignment results/multipolicy/exp1_3types/assign_B0.25.json`
- NIAH:
  `$PY -u -m textqa.inference --model $MODEL --name mp_exp1_3types_B0.25 --samples 10 --assignment ...`
- NExT-QA:
  `$PY -u -m videoqa.inference --dataset nextqa --model $MODEL --name mp_exp1_3types_B0.25 --limit 100 --assignment .../assign_B0.25_f32.json`
- Copy results from a run tree into the repo, with absolute paths removed:
  `python3 results/multipolicy/sync_results.py RUN_TREE` (`--dry-run` lists what would change).
- Figures and tables (CPU, partial results OK): `python3 results/multipolicy/make_figures.py`.
  It writes `figures/` and `tables.md`, with exact McNemar tests on the same ids.
- Head analysis:
  `python3 videoqa/multipolicy_heads.py results/multipolicy/profile_7b.jsonl results/multipolicy/exp1_3types/assign_B0.25.json`

### Queue runner (pause / insert)

**Frozen run copy.** The queue runs from a separate detached worktree at the reviewed
commit, never from the development worktree:

```
git -C /Users/parker/tinyML-final-project-multipolicy worktree add --detach /Users/parker/tinyML-final-project-run <reviewed-commit>
cd /Users/parker/tinyML-final-project-run
ln -s /Users/parker/tinyML-final-project/data/vnbench data/vnbench   # if not already there
ln -s /Users/parker/tinyML-final-project/data/nextqa data/nextqa
export RUN_ROOT=/Users/parker/tinyML-final-project-run
```

- The runner and `scripts/bench_multipolicy.sh` take the worktree root from `$RUN_ROOT`
  (default: their own checkout) and set `PYTHONPATH=$RUN_ROOT/mlx_vlm` from it. All
  other paths are relative to the code's own file.
- Results, checkpoints and logs go under `$RUN_ROOT/results/` (training runs:
  `$RUN_ROOT/results/multipolicy/<run>/`).
- To move the run copy to a newer reviewed commit, do it between queue items: `touch
  PAUSE`, wait for the current job to end, then `git -C $RUN_ROOT checkout --detach
  <commit>` and `rm PAUSE`.

`scripts/multipolicy_runner.py` runs `$RUN_ROOT/results/multipolicy/queue.txt` top to bottom:

- **Taking jobs.** It re-reads the file before every job, so you can edit, insert, reorder
  or delete lines at any time; the running job is not affected. See the runner docstring
  for the job syntax: `train`, `assign`, `swap`, `vnbench`, `vnord`, `vnfull`, `niah`,
  `nextqa`, `profile`, `analysis`, `efficiency`, `sh`.
- **Done and failed jobs.** A finished job's line moves to `queue_done.txt`. A job that
  fails 3 times moves to `queue_failed.txt`.
- **Waiting for the GPU.** Before each GPU job it waits until no other model process runs
  (the shared `busy()` pattern) and free memory is at least 20%. Jobs run under `nice -n 10`.
- **Resuming.** Every job resumes: training from its checkpoint, evals from their jsonl.

**Launch (LaunchAgent, survives the session ending and idling).**
`scripts/install_multipolicy_launchagent.sh` writes and loads
`~/Library/LaunchAgents/com.tinyml.multipolicy-queue.plist`. It runs
`scripts/multipolicy_launchd.sh` from `$RUN_ROOT`, which:

- holds a lock dir with a pid check;
- runs the runner under `caffeinate -i`;
- is rerun by launchd at login and 5 min after an error exit;
- removes the plist once `queue.txt` has no jobs left.

The runner writes a `HEARTBEAT` line every 5 min to
`$RUN_ROOT/results/multipolicy/runner.log`, and every error goes there with the
prefix `ERROR`.

```
RUN_ROOT=/Users/parker/tinyML-final-project-run bash $RUN_ROOT/scripts/install_multipolicy_launchagent.sh
# without launchd:
RUN_ROOT=/Users/parker/tinyML-final-project-run nohup caffeinate -i python3 $RUN_ROOT/scripts/multipolicy_runner.py \
    >> $RUN_ROOT/results/multipolicy/runner.log 2>&1 &
RUN_ROOT=... SPS=<s/step> python3 $RUN_ROOT/scripts/multipolicy_runner.py plan   # ETAs
```

- **Insert Exp2 next:** add a line at the top of `queue.txt` (just below the comments),
  e.g. `train exp2 exp2 --steps 100 --frames 16 --reg-weight 0.5 --lr 0.1`. It starts
  when the current job ends.
- **Pause:** `touch $RUN_ROOT/results/multipolicy/PAUSE`. No new job starts; `rm` it to
  continue.
- **Preempt now:** `touch PAUSE`, then kill the running job's python process. Its line
  stays in the queue and the try is not counted. Insert your line, then `rm PAUSE`.
  The killed job resumes later.
- **Optional items** are marked `# OPTIONAL` in `queue.txt`. Delete their lines to drop
  them.

## Status / results

See `tables.md` (generated) and the sections below, filled in as runs finish.
