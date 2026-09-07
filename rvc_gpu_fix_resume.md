# Resume: fix RVC training on the Windows GPU (RTX 5060 Ti)

## Why we're coming back to this
DDSP-SVC was adopted as a workaround for RVC training crashing on this GPU (see
`rvc_training_gpu_issue_summary.md` for the full original investigation). DDSP
training works and is fast, but real listening tests (Mac, CPU inference,
model trained on ~28 min of combined recordings, 500 epochs) show it's not
good enough quality-wise no matter how the inference-time sampling is tuned:

- `t_start=0.3` (anchored more to the raw DDSP synthesizer): audible
  background noise/hiss layered under the voice.
- `t_start=0.0` (fully model-generated): noise mostly gone, but the voice
  becomes noticeably robotic and drags/sounds too slow.
- `t_start=0.15` (middle ground): both problems at once, not a sweet spot.

Conclusion: this isn't an inference-parameter tuning problem, it's DDSP-SVC's
architecture (lightweight "Combtooth Subtractive Synthesiser" + reflow) hitting
a real quality ceiling with this amount of training data/epochs. RVC's
retrieval-augmented GAN approach is more mature and generally sounds more
natural — worth properly fixing rather than continuing to tune around DDSP's
ceiling.

RVC training also works on CPU (we proved this too, during the original
Windows CPU-fallback test), but at ~6 minutes/epoch it's far too slow to be
practical (500 epochs ≈ 50 hours) — CPU is not a real option for RVC. The
GPU fix below is the only path to both good quality AND practical training
time.

## What's already known (from the original investigation)
Full details in `rvc_training_gpu_issue_summary.md`. Short version:

- Training crashes with a **silent native access violation** deep inside
  `torch.autograd`'s backward pass, specifically during the **discriminator's
  backward()** call in `train_and_evaluate` (confirmed via
  `PYTHONFAULTHANDLER=1`).
- Ruled out already (all failed identically): stable `torch==2.11.0+cu128`,
  nightly cu128 (as of the original test date), `fp16_run` on/off,
  `torch.backends.cudnn.enabled` on/off, batch size 1 vs 4, driver version
  (was already current).
- Basic CUDA ops work fine on this GPU (`check_gpu.py` matmul passes, and
  `torch.stft` used in the forward pass also runs fine) — the gap is
  specifically in some backward-pass kernel, not general CUDA support.
- **Leading untested hypothesis** (identified but never tried before the DDSP
  pivot): the model uses PyTorch's **old** `torch.nn.utils.weight_norm` API
  extensively (confirmed via repeated deprecation warnings in every crash
  log: `torch.nn.utils.weight_norm is deprecated in favor of
  torch.nn.utils.parametrizations.weight_norm`). The old API has its own
  hand-written custom CUDA backward kernel, separate from ordinary autograd
  ops — a plausible narrow gap for Blackwell. The newer
  `parametrizations.weight_norm` decomposes into ordinary, already-working
  ops instead.

## What to try, in order

### 1. Try a fresh nightly torch build first (cheapest, do this first)
Significant time has passed since the original test — PyTorch ships nightly
builds continuously and Blackwell kernel coverage improves over time. It's
possible today's nightly just has the missing kernel now, with zero code
changes needed.

```
cd rvc_training
venv\Scripts\pip.exe uninstall torch torchaudio -y
venv\Scripts\pip.exe install --pre torch torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
set PYTHONFAULTHANDLER=1
venv\Scripts\python.exe infer\modules\train\train.py -e <existing-experiment-name> -sr 40k -f0 1 -bs 1 -te 10 -se 10 -pg assets/pretrained_v2/f0G40k.pth -pd assets/pretrained_v2/f0D40k.pth -l 1 -c 0 -sw 0 -v v2
```

(Reuses already-preprocessed data from a prior experiment if one still exists
under `rvc_training\logs\<name>\` — check first with `dir logs`. If not,
re-run preprocessing on any training source file first.)

If this now completes without an access violation, quality problem solved
with no further work — go straight to a full-length run.

### 2. If the crash persists, try the weight_norm API swap
This needs care — the old and new APIs are not drop-in replacements, and
getting the *removal* side wrong will break final checkpoint export even if
training starts working. Two things need to change together, consistently,
everywhere `weight_norm` is used in the model code (likely
`infer\lib\infer_pack\models.py`, `infer\lib\infer_pack\modules.py`, or
similar — grep for `weight_norm` across `infer\lib\infer_pack\*.py`):

- **Applying it**: `torch.nn.utils.weight_norm(module, name='weight', dim=0)`
  → `torch.nn.utils.parametrizations.weight_norm(module, name='weight', dim=0)`
- **Removing it** (used in the model's own `remove_weight_norm()` method,
  needed for final checkpoint export): `torch.nn.utils.remove_weight_norm(module)`
  → `torch.nn.utils.parametrize.remove_parametrizations(module, 'weight', leave_parametrized=True)`

Find every call site first (`grep -rn "weight_norm" infer\lib\infer_pack\`)
before changing anything, and change apply+remove pairs together. Test with
a short run (`-te 10 -se 10`) before committing to a full one — if export
breaks, the symptom will be a working training run but a corrupted/unusable
final `.pth`.

### 3. If both fail, try pinning an intermediate torch version
Not yet attempted. Blackwell kernel coverage has been added incrementally
release-by-release, so a version between the original stable (2.11.0) and
whatever nightly is current might have this specific kernel where both ends
are missing it. Try e.g. `torch==2.8.*+cu128` or `2.9.*+cu128` explicitly
pinned (not `--pre`, not unpinned latest).

## If none of it works
Fall back to DDSP training on CPU (already working, just slow to iterate on)
and focus improvement effort on more/better training data instead of
architecture — but try the above first, since a working RVC-GPU path is
strictly better if achievable.
