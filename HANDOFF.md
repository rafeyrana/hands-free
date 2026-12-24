# Hands Free · Handoff

## First run

Open this folder on an Apple Silicon Mac. Read README.md, the experiment report and the local review page. Use the [v0.1.0 release](https://github.com/rafeyrana/hands-free/releases/tag/v0.1.0) with its matching source checkout. Install Git, GitHub CLI and uv, then run these commands from the project root. Leave the weights zipped.

```bash
bash lab setup
gh release download v0.1.0 -p 'hands-free-models.zip*' -D private
(cd private && shasum -a 256 -c hands-free-models.zip.sha256)
bash lab restore private/hands-free-models.zip
bash lab verify
bash lab test
bash lab demo
open results/review.html
```

Use the [JSON lines interface](README.md#local-inference-interface) for application integration. Run `bash lab latency --out results/mac-cpu.json` to compare warm CPU timings with [the Linux reference](results/latency-cpu.json).

The preview runs our two local text models. It cannot operate the computer. The separate `bash lab pair --ids ch17 ch18 ch19 ch20` command downloads the released decision stack and replays four negations without making changes. The Mac dry run `bash lab dry` needs Accessibility permission. Keep live execution off when evaluating.

## What is here

| Area | Files | Role |
|---|---|---|
| Entry points | lab, runtime.sh, integration/ | Python environment, external dependency setup, artifact verification, calibration bridge |
| Data | dataset.py, corpus/, evals/challenge.jsonl, cases.py | Public English data, split hashes, 32 custom challenges, private case compiler and microphone recording |
| Training | train_gate.sh, slots.py, prepare.py | Fine-tune the gate and argument extractor, select examples for the action adapter |
| Larger jobs | train_pair.sh, train_goals.sh, train_speech.sh | Full-size training procedures requiring additional compute and data |
| Evaluation | bench.py, demo.py, infer.py, speech.py, compare.py, review.py, latency.py, verify.py | Replay prefixes, inspect predictions, score speech, compare runs and generate a review page |
| Run records | checkpoints/, results/, tests/ | Exact training IDs, selected prefixes, logs, metadata, hashes, scored outcomes and automated tests |

The two fine-tuned models are adaptations of MiniLM. They consist of one gate tensor file and two argument extractor files. The ZIP restores them to their expected paths. It does not include optimizer state. The exact gate training command can be rerun from the pretrained base.

The repository includes our evaluation outputs for both the released baseline and our experiments. The external Mac runtime, underlying training framework and speech recognizer are installed separately. Their source trees, logos, model weights and example data are excluded from Git. The Mac integration introduces a dry-run-only route for calibrated custom pairs and corrects a two-line upstream tokenizer fixture. Upstream notices remain with each dependency. The prepared training ID files refer to data rebuilt locally by setup.

## Evidence and open work

* Linux CPU verification reproduced the four command and context file hashes, the 205-case gate predictions and 17/22 argument results. The suite passed 285 checks with four optional fixture-dependent skips.
* The experimental gate recovers all 55 actionable targets in its first 16 options. On 32 Mac-specific challenges the raw final winner was correct on 15, versus 21 for the released gate. Keep the released pair for Mac dry runs.
* The released decision stack passed 17/19 clean text cases and 10/19 matched speech cases. The small research sample has no Mac execution measurement. Use your own recordings to test generalization.
* The full-size action adapter has 3,121 training examples ready, plus 264 selected validation examples. It has not been fine-tuned here. Only the tiny smoke test exercised the whole training sequence. Apple GPU compatibility, full Mac control, custom speech training and multi-step learning remain unverified.
* Next, collect separate training and test screen states from your actual apps. Prioritize negations, changed intent, long arguments and names. Record test speakers separately. Evaluate on an untouched split before switching models. Keep recordings, screen captures, credentials and private results out of version control.

For a new local coding chat, begin with “Read HANDOFF.md and README.md. Check the Mac hardware and run the offline tests and preview first. Keep live actions off. Compare the baseline with my own recordings before changing training.”
