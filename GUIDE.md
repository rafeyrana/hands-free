# Hands Free · Experiment guide

Start with the [release setup](README.md#run-on-a-mac) or use the manual download instructions below.

A local Mac voice-control lab. Train two small text models, compare proposed actions word by word and test the complete released speech and action pipeline in dry-run mode.

**Start with the [results](results/REPORT.md) and [case review](results/review.html).** Download the HTML and open it locally for search, filters and predictions after each word. See [HANDOFF.md](HANDOFF.md) for the current state and [TECHNICAL.md](TECHNICAL.md) for training details.

## 1. Setup on your Mac

Use a native Apple Silicon terminal on macOS 14 or later with Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). Install Git through Xcode Command Line Tools if needed. Allow roughly 12–20 GB free for a Python environment, released models, caches and experiments. This excludes speech-training corpora. Start in the extracted or cloned project folder.

```bash
# If needed and using Homebrew
brew install uv
bash lab setup
bash lab test
bash lab restore ~/Downloads/hands-free-models.zip
bash lab verify
bash lab demo
bash lab demo --screen notes --interactive
open results/review.html
```

Setup creates a Python 3.12 environment and installs three pinned external dependencies in `~/.cache/hands-free/v1`. Their original licenses and source metadata stay there. Set HANDS_FREE_DEPS to an absolute external directory to choose another cache. Setup rebuilds the example data locally. The repository does not contain a third-party checkout, app release, bundled upstream model or private recordings. See [NOTICE.md](NOTICE.md) for provenance and rights.

The separate hands-free-models.zip supplies our gate and argument extractor. Leave it zipped for the restore command, which checks three SHA-256 digests before installation and preserves conflicting existing files. Without that archive, train your own models in section 4 or use the released models in section 2. The demo shows raw rankings and extracted arguments. It cannot control your Mac. For the local gate it reuses the architecture and tokenizer of the argument model, then replaces the weights with the entire trained gate state.

The optional `bash lab smoke` exercises training and replay on tiny random models. Its purpose is to test the code path. Its accuracy is meaningless for the real system.

## 2. Test the released end-to-end model without granting Mac control

```bash
bash lab pair --ids ch01 ch07 ch18 --out results/three.json
bash lab pair --source challenge --out results/mac-32.json
bash lab pair --out results/pair-all.json
```

The first pair command downloads the released gate, d1-2B base, Kinglet action LoRA and span extractor. Expect about 4 GB. This loads pinned custom Transformers model code from Liquid AI, see [NOTICE.md](NOTICE.md). Use a trusted isolated environment. Data stays on the machine in this workflow. Re-run with `HF_HUB_OFFLINE=1` after the necessary weights are cached. CPU BF16 inference is available for the evaluator and can be very slow. It uses MPS on supported Macs and CUDA where available.

Read the JSON under rows. Each trace entry contains the words heard, the deciding component and its decision. An end signal asks the action model even if the gate never opened. This evaluator simulates a single step and stops at its first terminal selection, recording leftover words. It does not model the live event queue, full connective handling, screen changes, app permissions or actual side effects. For chained commands use the included kinglet.end_to_end pipeline. Keep input files, model versions, eagerness and fast-path setting fixed for comparisons. The evaluator defaults to careful mode, 16 candidates and the app shortcut off. Add `--fast-path` to test the exact app-opening rule or `--eagerness eager` to change the timing policy.

## 3. Try it against the actual Mac

The commands here use the released pair unless explicitly marked pilot. They start with local Kinglet and Earlybird, held text, disabled goal mode, local handoff, no trace saving, no browser tabs and no screenshot fallback. The model downloads require an initial connection. The upstream app has other optional services. Keep the local settings in place when working with private data.

```bash
bash lab dry        # type a command, dry run in the terminal
bash lab voice      # microphone in the terminal, dry run
bash lab show       # interface starts in Show me, the menu can switch to Act
```

For screen access grant Terminal or your terminal app **Accessibility** in Privacy & Security and reopen the terminal if prompted. Grant Microphone only when testing voice. The full app may request Screen Recording or Automation for other features. In the UI hold Control + Option to talk, use Control + Option + T for typed commands, and press Escape twice to stop. Use disposable documents in a separate test account. Verify targets and refusals in the non-UI dry run first.

**The following optional command performs real actions.** Its default allow-list is Notes. Even a permitted edit can lose work. Use the released weights on a throwaway note and keep confirmations on. The app allow-list is a policy control, not a system sandbox.

```bash
APPS=Notes bash lab live
```

Do not test irreversible actions on real accounts. The command above never uses the experimental checkpoints. For a fully trained custom pair with finite fitted thresholds, `RUNS=runs/pair bash lab pilot` is restricted to a non-UI dry run with the released slot filler. Do not reuse another gate's thresholds.

## 4. Reproduce training locally

```bash
bash lab build
bash lab train
bash lab eval --gate runs/gate --out results/my-gate.json
bash lab compare results/released-gate.json results/my-gate.json --out results/changes.json
bash lab review results/released-gate.json results/my-gate.json --out results/my-review.html
open results/my-review.html
bash lab slots --fit --model runs/slots --out results/my-slots.json
bash lab demo --gate runs/gate --slots runs/slots --text 'find files called winter budget'
bash lab prepare --gate runs/gate --out runs/examples
```

The first training run downloads a pinned [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) base. No paid teacher, API key or CUDA GPU is required for these steps. Build rewrites corpus/train, corpus/test and corpus/manifest.json from the included English file and generator. Keep custom data in private/. The supplied gate runs 180 optimizer updates on CPU. Best checkpoint selection uses development loss. Rerun the same train command after interruption to resume last/. It verifies input hashes. For a new run use e.g. `DEVICE=mps STEPS=360 OUT=runs/gate-360 bash lab train`. The CPU run is verified. MPS training is unverified. For a fresh slot run use a new --model folder.

Prepare batches the gate's prefix queries, then uses the original action example sampler to select moments for the next model. It fits thresholds only on development commands. Activation statistics on the test set are diagnostics. The 2B training and full calibration happen in section 7.

## 5. Write your own evaluations and train on your screens

Browse the included inventory. Route, slot and tier names matter.

```bash
bash lab cases list
bash lab cases list --screen finder --find search
mkdir -p private
cat > private/eval.jsonl <<'LABELS'
{"id":"mine01","screen":"finder","text":"can you find the file called winter plans","target":"route:finder.search","slots":{"query":"winter plans"},"tag":"files"}
{"id":"mine02","screen":"finder","text":"do not open my mail now","target":"none","tag":"negation"}
{"id":"mine03","screen":"finder","text":"bring up notes for a second","target":"app:Notes","fire_at":3,"tag":"timing"}
LABELS
bash lab cases compile --labels private/eval.jsonl --out private/test
bash lab eval --data private/test --gate released --out private/before.json
bash lab eval --data private/test --gate checkpoints/massive-gate --out private/after.json
bash lab review private/before.json private/after.json --out private/review.html
bash lab pair --data private/test --out private/system.json
```

Write one JSON object per line. For a completed one-step action, target is an actual candidate ID. Use `none` when no action is appropriate, `handoff` when planning is required. A positive fire_at names the earliest one-based word count that justifies acting. Zero or omission means the complete step. For an irreversible target wait for all words. Give every required slot as an exact whole-word substring. Use lowercase spoken forms for voice tests. For multiple acceptable actions or steps use the schema in the dependency cache under kinglet-training/docs/data-format.md.

**For real captures** close unrelated windows and personal data, then switch to a clean target window during the countdown.

```bash
bash lab capture
bash lab cases list --data private/captures
bash lab cases list --data private/captures --find search
```

Capture appends screens. Inspect contexts.jsonl and private sidecars locally. The compiler adds the live route overlay. Write private/mac-test.jsonl and private/mac-train.jsonl using the actual screen IDs and available candidate IDs. Prepare different screen states, commands and speakers for the test set. Do not blindly label the model's own actions as correct. Record what a person intended and what state should follow.

```bash
bash lab cases compile --data private/captures --labels private/mac-test.jsonl --out private/mac-test
bash lab cases compile --data private/captures --labels private/mac-train.jsonl --extend corpus/train --against private/mac-test --out private/mac-train
TRAIN=private/mac-train TEST=private/mac-test OUT=runs/personal bash lab train
bash lab eval --train private/mac-train --data private/mac-test --gate released --out private/mac-base.json
bash lab eval --train private/mac-train --data private/mac-test --gate runs/personal --out private/mac-new.json
bash lab compare private/mac-base.json private/mac-new.json --strict
```

Compile refuses to replace an existing folder. Version your sets. --strict exits 1 for any new failure, rank loss, early proposal, false proposal or missing confirmation. For ordinary exploration omit it and inspect changes. A gate proposal does not imply the policy would act. Require pair-level and dry-run evidence before promoting any model. The build checks normalized text overlap, and bench marks token-set Jaccard similarity of 0.8 or more. You still need to group speakers, paraphrases, screens and tasks yourself. Keep a sealed final test set separate from the review suite you use to iterate.

## 6. Evaluate real speech

```bash
bash lab cases record --data private/test --seconds 5 mine01 mine02 mine03
bash lab speech --data private/test --out private/asr.json
bash lab demo --wav private/voice/mine01.wav
bash lab pair --data private/test --speech private/asr.json --out private/spoken.json
```

Recording starts only when you press Return. Use one utterance per file. Existing WAV files also work, named by case ID. Use --folder to separate speakers. The recognizer resamples to mono 16 kHz. The report scores committed words, final transcript and word emission times. Compare private/system.json from section 5 with private/spoken.json by ID. Verify the speech report's clip count, since only cases with audio are matched. A transcription failure can remove a negation. Do not rely on a word error rate alone.

For reproducing the small noncommercial SLURP test or training the recognizer, see [the technical notes](TECHNICAL.md). Do not mix that test audio into training.

## 7. Train your own 2B adapter when compute is available

Use a separate GPU environment. The reference training configuration used one 48 GB CUDA GPU. The minimum memory is unknown. The full adapter job was **not run** in the 8 GiB CPU workspace. Start from the separate, restored model archive for adapt.

```bash
# Linux with a BF16-capable NVIDIA GPU and supported driver
TORCH_BACKEND=auto bash lab setup
DEVICE=cuda RUNS=runs/pair bash lab adapt
```

Adapt verifies the corpus matches the restored gate, reuses that checkpoint and its selected training moments, then trains the action LoRA, fits thresholds and evaluates it. For your own training data use a new run directory. Use the same TRAIN and TEST for every subsequent diagnostic.

```bash
TRAIN=private/mac-train TEST=private/mac-test DEVICE=cuda RUNS=runs/custom bash lab train-full
bash lab pair --gate runs/custom/gate --action runs/custom/action --thresholds runs/custom/thresholds.json --data private/mac-test --train private/mac-train --out private/pair-custom.json
```

The second command uses the released slot filler. Pass `--slots runs/slots` to test your own. train-full defaults to the short gate schedule. For a sufficiently large dataset use `RECIPE=upstream DEVICE=cuda RUNS=runs/large bash lab train-full` to use the 8,400-step reference gate config. Training that long on these few templates risks memorization.

On a large-memory Apple Silicon Mac the experimental command is `DEVICE=mps RUNS=runs/mac-pair bash lab adapt`. The upstream trainer uses float32 outside CUDA. This wrapper uses micro-batch 1, gradient accumulation 32, activation checkpointing and MPS operation fallback. Python, PyTorch and model-code compatibility and peak memory are unverified there. Avoid committing to a long run on a memory-constrained Mac. A successful CPU smoke test cannot establish that MPS will work.

Read runs/pair/eval/test/strict.json and end_to_end.json. The native script tests per-word decisions and command replay using reference screen transitions. It separately models the confirmation rule. It does not click on a Mac or verify UI state. The native scorer can output a negative infinite end floor if fewer than 200 correct end decisions are available on development data. Our 145-command development split cannot support that fit. Offline study is still possible. The pilot bridge rejects nonfinite thresholds. Collect more representative labels and recalibrate before trying that bridge.

## Where to go next

Read [TECHNICAL.md](TECHNICAL.md) for the architecture, datasets, advanced workflows and source links. See [NOTICE.md](NOTICE.md) for model and dataset terms. Local reports can contain screen text, transcripts and names. Keep them private. Only load training checkpoints you trust.
