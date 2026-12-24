# Hands Free

Hands Free is a local research environment for **streaming voice control on Apple Silicon**. Given a list of available controls and the words heard so far, the system decides whether to wait, propose an action, decline or defer to a planner. The main engineering problem is deciding *when enough has been said*. A correct search issued one word early can lose half the query.

[Mac setup](#run-on-a-mac) · [Architecture](#runtime-architecture) · [Training](#training-and-data) · [Results](#results) · [Benchmarks](#benchmarks) · [Model card](MODEL_CARD.md) · [Experiment guide](GUIDE.md) · [Release](https://github.com/rafeyrana/hands-free/releases/tag/v0.1.0)

**Version 0.1.0 includes two CPU fine-tunes and their evaluations.** Both the new and baseline gates retrieved the correct action in the first 16 candidates on all 55 actionable cases. The new gate proposed fewer actions on non-action labels, but its raw answer on Mac challenges fell from 21/32 to 15/32. The new argument extractor also regressed. Use the experiments to inspect errors and train the next version. Keep the external baseline for full decision replays.

| Path | Models used | What the output establishes |
|---|---|---|
| `bash lab demo` and `bash lab infer` | Our MiniLM gate and span extractor | Raw rankings and argument spans for a fixed screen. No execution capability. |
| `bash lab eval` and `bash lab slots` | One baseline or experimental component at a time | Retrieval, prefix behavior and span extraction with known routes |
| `bash lab pair` | Baseline gate, d1-2B with action adapter, thresholds and span model by default | First terminal decision in a simulated one-step interaction |
| `bash lab dry` and `bash lab voice` | Baseline Mac runtime, plus Earlybird for speech | Proposals against a real Mac screen, with execution disabled. Untested on this Linux host. |

The exact private training corpus and historical benchmark for the baseline are unavailable. This repository implements a new data pipeline, training runs, evaluation harness and integration around pinned external model and runtime libraries. [Technical notes](TECHNICAL.md) distinguish the published training recipe from the experiments performed here.

## Run on a Mac

Use a native arm64 terminal on macOS 14 or later. Install Git, Homebrew and Xcode Command Line Tools if missing. Allow about 12–20 GB free for the environment, model caches and experiments. The preview requires neither microphone nor Accessibility permission.

```bash
brew install gh uv
gh auth status || gh auth login
gh repo clone rafeyrana/hands-free
cd hands-free
git switch --detach v0.1.0

bash lab setup
gh release download v0.1.0 -p 'hands-free-models.zip*' -D private
(cd private && shasum -a 256 -c hands-free-models.zip.sha256)
bash lab restore private/hands-free-models.zip
bash lab verify
bash lab test
bash lab demo
open results/review.html
```

Start a branch with `git switch -c mac-experiments` before editing. If already signed in to GitHub CLI, use the account that can read the private repository. To use a downloaded ZIP directly, pass its path to `bash lab restore`. [HANDOFF.md](HANDOFF.md) has the session checklist.

* `setup` creates a Python 3.12 environment and reconstructs the screens and labeled corpus. [Bootstrap](integration/bootstrap.py) verifies three dependency commits, keeps their sources outside the checkout in `~/.cache/hands-free/v1` and applies the [Mac integration patch](integration/mac.patch).
* `restore` stages and checks the three tensor files against [SHA-256 digests](checkpoints/weights.json). It refuses conflicting files. The archive contains no optimizer state. The Git checkout supplies the [configuration and tokenizer](checkpoints/metadata.json).
* `verify` runs offline. It checks the restored artifacts, four input hashes, split membership, action sampler IDs and per-case agreement with the reference predictions. Expected output is `Matched 205 commands, 1159 prefixes and 22 known-route slot predictions.` A mismatch indicates drift worth inspecting. The reference includes known mistakes.
* `test` runs project and dependency tests. The [review page](results/review.html) is a self-contained HTML file. Open it locally and select **Regressions** to compare decisions after each word.

Initial setup requires a connection. The separate `pair` command fetches roughly 4 GB of baseline weights and loads pinned custom Transformers code. The two local models can be evaluated offline after setup and restore. See [model and data terms](NOTICE.md).

## Runtime architecture

The system ranks **textual affordances**. Each screen has a context ID and an ordered set of candidate IDs. A candidate describes a menu item, app, system operation or route, including its label, application, detail, risk tier and slot names. Native handles stay in the execution layer. If the intended control is missing from the screen inventory, retrieval cannot recover it.

```mermaid
flowchart TD
    MIC["Microphone or WAV<br/>16 kHz mono"] --> ASR["Earlybird<br/>streaming recognition"]
    ASR --> WORDS["Committed words<br/>pending step"]
    TXT["Typed command"] --> WORDS
    MAC["Accessibility tree, menus,<br/>apps and routes"] --> CTX["Screen snapshot<br/>candidate IDs and labels"]
    CTX --> CACHE["Gate option embeddings<br/>cached per screen"]
    CACHE --> GATE["MiniLM gate<br/>prefix vs. all options"]
    WORDS --> GATE
    GATE --> WHEN{"Gate open or<br/>end signal?"}
    WHEN -->|No| WAIT["Wait for more words"]
    WHEN -->|Yes| BIG["d1-2B and action LoRA<br/>top 16 plus three special answers"]
    BIG --> POLICY{"Timing and<br/>end policy"}
    POLICY -->|Wait| WAIT
    POLICY -->|None or handoff| STOP["No direct operation"]
    POLICY -->|Candidate ID| SPAN["Resolve required arguments<br/>with span model"]
    SPAN --> PLAN["Proposed ID, arguments and tier"]
    PLAN --> REPLAY["Offline evaluation<br/>or Mac dry run"]
    PLAN -->|Explicit live mode only| GUARD["Resolve target and check permissions<br/>confirm final-tier actions"]
    GUARD -->|Allowed| OS["Native operation and screen refresh"]
```

The diagram shows the learned decision path. The Mac runtime also has a shortcut for exact app-opening commands. [One-step replay](bench.py) disables that rule by default, stops at the first concrete proposal or end decision and reports leftover words. It never operates a Mac. Multi-step transitions, stale handles and observed postconditions need separate tests.

### 1. Prefix generation and recognition

Earlybird is an approximately 29M-parameter streaming English recognizer. Live recognition consumes 80 ms audio chunks and uses confidence, word boundaries and stability to commit words. The final transcript can differ from the committed stream. [Speech evaluation](speech.py) records both and sends the committed words to replay. Replacing them with the final transcript would give the decision model information it did not have at the time.

### 2. Gate and shortlist

The experimental gate shares a six-layer MiniLM encoder between the prefix and the options. Each layer has 12 attention heads and a 1,536-wide feed-forward block. Masked mean pooling followed by L2 normalization gives a 384-dimensional vector. The options include three textual special answers, `@not_yet`, `@none` and `@handoff`. Options use at most 24 tokenizer tokens and the prefix uses at most 40.

For a screen with $N$ candidates, the cached matrix $V$ has shape $(N+3)\times384$. An incoming prefix produces a query $q$. The learned log scale $a$ starts at $\log(1/0.05)$. The gate computes

$$
z = \min(\exp(a),100)\,Vq,\qquad
g = z_{\mathrm{wait}}-\max_{i\in\mathrm{candidates}}z_i .
$$

A lower gap $g$ makes an action-model call more likely. Sorting only the concrete scores gives the shortlist. The raw diagnostic winner is the maximum over **all** scores. A correct item can rank first among controls even when the model prefers to wait. Cache entries must change when the candidate inventory changes.

### 3. Action model and timing

The baseline uses LiquidAI d1-2B with a rank-16 LoRA. It jointly scores the pending text, shortlisted controls in screen order and the special answers. Let $b$ be the best non-wait answer and $m=\log p(b)-\log p(\mathrm{wait})$. The [recorded careful policy](results/paired-negations.json) uses the following rules.

| Event | Condition | Decision |
|---|---|---|
| New prefix | $g > 5.153695$ | Skip the large model and wait |
| Gate opens | $g \le 5.153695$ | Score the top 16 controls and special answers |
| Mid-utterance | $b$ is a control and $m > 5.420972$ | Propose the control now |
| Other mid-utterance outcomes | Includes provisional none or handoff | Keep listening |
| End of step | Even if the gate stayed closed | Score the last prefix or reuse its scores. Choose $b$, falling back to none if $m \le -4.299392$. |

Those three numbers belong to the **baseline pair**. The experimental gate needs a matching adapter and fresh calibration. A raw gate output must never authorize an operation.

The following [recorded trace](results/paired-negations.json) is case `ch18`. The new isolated gate favored deletion at the last word. The full baseline used two action-model calls and ultimately declined.

```mermaid
sequenceDiagram
    participant W as Word stream
    participant G as Baseline gate
    participant A as Action model
    participant P as Policy
    W->>G: don't
    G-->>P: Closed, wait
    W->>G: don't delete
    G-->>P: Closed, wait
    W->>G: don't delete this
    G->>A: Shortlist and prefix
    A-->>P: Abstention, keep listening
    W->>G: don't delete this note
    G->>A: Shortlist and complete text
    A-->>P: Abstention, keep listening
    W->>P: End of utterance
    P->>P: Reuse final scores, return @none
```

### 4. Exact arguments and execution

A separate MiniLM encodes the selected route and slot name alongside the words. A 384-to-2 linear layer scores start and end boundaries. The decoder chooses non-overlapping spans of at most 40 words and copies the original words. It cannot invent a missing name. The evaluator requires an exact argument dictionary and simulated confirmation for final-tier selections.

Run `bash lab demo --screen finder --text 'find files called summer budget'` to see the experimental models in isolation.

| Pending words | Wait gap | Raw winner |
|---|---:|---|
| find | 8.66 | `@not_yet` |
| find files | 3.56 | `@not_yet` |
| find files called | 2.47 | `@not_yet` |
| find files called summer | −0.51 | `route:finder.search` |
| find files called summer budget | −1.05 | `route:finder.search` |

At the last word the span model returns `{"query":"summer budget"}`. The route already ranked first at “summer”. To verify a real execution, check that Finder's search field contains the complete query and that the intended window still has focus. Neither condition is observable in the offline trace.

## Local inference interface

[`infer.py`](infer.py) keeps both experimental models in one CPU process and caches each screen's vectors on first use. It reads one JSON object per line from standard input. Supply the **whole pending prefix** on each request. Each request is independent. The process opens no network port and cannot operate the Mac.

```bash
bash lab infer <<'JSONL'
{"id":"q1","screen":"finder","text":"find files called"}
{"id":"q2","screen":"finder","text":"find files called summer budget"}
JSONL
```

| Field | Contract for schema 1 |
|---|---|
| Input | Exactly `id`, `screen` and `text` as nonempty strings. Use `bash lab cases list` for available screens or pass `--data private/captures`. |
| Identity | `schema`, `model`, request `id` and `preview_only: true` |
| Ranking | `winner` over all answers, `wait_gap` in logit units and `top16` concrete IDs in score order. These are uncalibrated. |
| Arguments | `tier` and `slots` for the raw winning control. Special answers return a null tier and empty slots. |
| Errors | Malformed requests, unknown screens and overlength queries return an `error` record. The stream continues and exits nonzero if any request failed. Startup failure stops the process. |

Standard output contains JSON lines. Diagnostics go to standard error. The adapter rejects queries beyond the gate's 40-token limit to avoid dropping a correction at the end. Slots can contain sensitive text. Keep saved responses in `private/`. Use `lab pair` for the calibrated baseline path.

## Training and data

### Corpus construction

[`dataset.py`](dataset.py) reads the included Amazon MASSIVE 1.1 en-US file, maps a subset to Mac controls or special answers and merges the results with templates and dependency examples. It preserves MASSIVE train/test partitions, gives held-out wording precedence during deduplication and assigns the full command to one split before creating prefixes.

```mermaid
flowchart TD
    M["697 MASSIVE train<br/>weak labels"] --> POOL["1,449 development-pool commands"]
    T["685 templates and<br/>67 example commands"] --> POOL
    POOL -->|Seed 13| TR["1,304 train<br/>6,926 prefixes"]
    POOL -->|Seed 13| DV["145 validation<br/>733 prefixes"]
    TR --> G["Gate training<br/>180 updates"]
    DV -->|Select lowest loss| G
    TR --> S["Span training<br/>130 labeled spans"]
    DV -->|14 validation spans| S
    G --> SEL["Gate-conditioned sampler<br/>3,121 train and 264 validation"]
    SEL -.-> L["Next run on GPU<br/>d1-2B LoRA"]
    L -.-> CAL["Fit decision thresholds<br/>on development predictions"]
    HOLD["173 MASSIVE test and<br/>32 Mac challenges"] --> TEST["205 commands<br/>1,159 prefixes"]
    TEST --> EVAL["Score and compare<br/>per-command traces"]
    G --> EVAL
    S --> EVAL
```

| Property | What was measured |
|---|---|
| Concrete labels in MASSIVE training pool | 177/697. The rest teach no action or handoff. 627 of the 697 examples entered the training partition. |
| Test composition | 55 concrete actions, 112 none, 38 handoff. Of the 55 actions, 33 come from MASSIVE and 22 from the Mac challenges. |
| Contexts | Four shared simulated screens. Finder has 75 controls, Notes 76, Spotify 70 and Mail 72. |
| Leakage | Zero normalized string matches across the pool and test. Forty test commands share token-set Jaccard similarity ≥ 0.8 with the pool. The baseline's private training overlap is unknown. |

A public intent is a weak label for a Mac operation. For instance, “unmute” maps to a toggle whose effect depends on the current state. These screens do not measure transfer to a different user's applications. Keep a second untouched evaluation set for promotion decisions.

[Corpus counts](corpus/manifest.json) · [Exact split](checkpoints/massive-gate/split.json) · [Input hashes](checkpoints/massive-gate/inputs.json) · [Authored tests](evals/challenge.jsonl)

### Gate optimization

One example is a screen, a word prefix and an acceptable set $A_t$. For “open notes please” with `fire_at=2`, the targets are wait, then either wait or Notes, then Notes. This avoids penalizing the model for waiting when an early action is permissible. Handoff labels may allow early deferral. The weighted loss uses the total probability assigned to the acceptable set.

$$
\mathcal L = -\frac{1}{\sum_t w_t}\sum_t w_t
\log\left(\frac{\sum_{i\in A_t}\exp(z_{ti})}{\sum_j\exp(z_{tj})}\right)
$$

Final words carry weight 3 and other words carry weight 1. The gate updates all 22,713,217 parameters, including the learned scale. AdamW uses encoder LR $3\times10^{-5}$, scale LR $10^{-3}$, weight decay 0.01, gradient clipping at 1 and 12 warmup updates. Each batch samples 16 prefixes from one screen with candidate subsampling and shuffling. The 180 updates produced 2,880 sampled positions, less than one nominal pass over 6,926 prefixes. Repeated samples are possible.

| Update | Development loss | Final actionable candidate ranked first |
|---:|---:|---:|
| 0 | 3.07455 | 80.23% |
| 60 | 0.66171 | 88.37% |
| 120 | 0.47426 | 94.19% |
| **180** | **0.40679** | **97.67%** |

[Resolved configuration](checkpoints/massive-gate/best/config.yaml) · [Optimizer log](checkpoints/massive-gate/train_log.jsonl) · [Development metrics](checkpoints/massive-gate/dev_metrics.jsonl)

### Argument extraction

[`slots.py`](slots.py) fine-tunes a separate 22,713,216-parameter encoder plus a 770-parameter head. Each row pairs a route and slot description with the spoken text, capped at 128 tokenizer tokens. The first exact whole-word match defines the training boundaries. The loss averages start and end cross-entropies. Training uses seed 29, batch 16, AdamW and learning rates of $5\times10^{-5}$ for the encoder and $10^{-3}$ for the head.

[Epoch 8](checkpoints/slots/meta.json) minimized development loss. All 14 development rows were correct from epoch 3 onward. Only 17 of 22 test cases were exact. A small, repetitive validation set gives weak evidence about longer names, dictation and repeated words.

### The next action adapter

[`prepare.py`](prepare.py) uses the selected gate to sample 779 required actions, 454 optional action-or-wait cases, 525 fixed answers, all 666 waits that opened the gate and 697 sampled waits that did not. That gives **3,121 training moments**, 264 selected validation moments and 733 development prefixes reserved for threshold fitting. [Selection counts](checkpoints/action-examples/stats.json)

The [full training wrapper](train_pair.sh) uses a frozen d1-2B base, rank 16, alpha 32, dropout 0.05, effective batch 32, two epochs and LR $10^{-4}$. Training uses up to 32 shuffled candidates, inserting an acceptable target on retrieval misses. Evaluation uses actual retrieval and fits thresholds for different shortlist sizes. The tiny CPU smoke run exercised the pipeline. **Full-size action fine-tuning is pending.**

| Development recall target | Fitted gate cutoff | Eligible development prefixes passed | Eligible test prefixes passed | All test prefixes passed |
|---|---:|---:|---:|---:|
| 95% | 1.1854 | 135/142 | 60/67 | 141/1,159 |
| 98% | 2.9333 | 140/142 | 65/67 | 248/1,159 |

The higher cutoff admits five extra eligible prefixes at the cost of 107 more possible calls. Actual call counts also depend on early termination and end signals. [Activation data](checkpoints/action-examples/activation.json)

The end-floor estimator allows a 0.5% tail. It needs at least 200 **correct** development end decisions to resolve one observation there. The current 145-command split cannot provide that. Collect more independent labeled commands before fitting a deployable pair. The [Mac pilot](integration/pilot.py) rejects nonfinite cutoffs.

## Results

### Gate diagnostics on text

Both columns score the same 205 commands. Candidate ranks ignore the special answers. Raw final accuracy includes them. A full-prefix pass requires an acceptable winner after every word. These are internal gate diagnostics. The complete policy can override them.

| Metric | External baseline | Experimental gate |
|---|---:|---:|
| Concrete retrieval at 1 | 50/55 | 51/55 |
| Concrete retrieval at 16 | 55/55 | 55/55 |
| Correct raw final answer | 62/205 (30.2%) | 134/205 (65.4%) |
| Every prefix acceptable | 43/205 | 80/205 |
| Final answer on actionable commands | 42/55 | 39/55 |
| Correct none | 2/112 | 69/112 |
| Correct handoff | 18/38 | 26/38 |
| False final concrete proposal on none or handoff | 39/150 | 4/150 |
| Commands with a wrong concrete proposal before the last word | 33/205 | 23/205 |
| MASSIVE test final answer | 41/173 | 119/173 |
| Mac challenge final answer | 21/32 | 15/32 |
| Final answer after excluding near matches | 58/165 | 104/165 |

**What changed.** The 72 additional correct final answers break down into 67 more correct none decisions, eight more correct handoffs and three fewer correct concrete actions. On the 55 actionable cases, the new gate waited 11 times at the end, deferred once and chose the wrong action four times. Increasing the shortlist size cannot recover these errors on this suite. Inspect the timing policy and labels first.

[Baseline predictions](results/released-gate.json) · [Experimental predictions](results/trained-gate.json) · [87 gains and 15 regressions](results/gate-changes.json)

### Exact arguments and speech

| Test | Baseline | Experimental |
|---|---:|---:|
| All argument values exact given the correct route | [22/22](results/released-slots.json) | [17/22](results/trained-slots.json) |

For `ch12` the experimental extractor reduced “please call me later” to “later”. Correct route selection would hide this failure. Record both ID accuracy and exact values.

The following diagnostic uses the **entire external baseline** on 19 matched SLURP recordings and the same 19 reference texts. No experimental model was substituted.

| Metric | Reference text | Committed speech |
|---|---:|---:|
| Correct terminal ID or special answer | 17/19 | 11/19 |
| Exact outcome, including arguments | 17/19 | 10/19 |
| Exact actionable requests | 11/11 | 7/11 |
| False proposals on none or handoff | 1/8 | 4/8 |

There were 50 committed-word errors and 52 final-transcript errors per 100 normalized reference words. Only five committed transcripts matched exactly. Word timing is scored only when the replayed text equals the reference. This small convenience sample cannot estimate live microphone accuracy. A separate, targeted check of four negations returned none in all four baseline replays. Those cases were chosen after inspecting errors.

[Speech results](results/audio-summary.json) · [Text traces](results/paired-text.json) · [Research sample reproduction](TECHNICAL.md#optional-audio-reproduction) · [Full report](results/REPORT.md)

## Benchmarks

[`bash lab latency`](latency.py) measures sequential, batch-one CPU calls with the two experimental checkpoints. The reference host was a Linux x86-64 VM on an AMD EPYC 9V74, limited to two CPUs and 8 GiB RAM. Python 3.12.14, PyTorch 2.16.0+cpu and Transformers 5.27.1 used two intra-op threads and one inter-op thread.

| Component | Timed calls | p50 | p95 | p99 |
|---|---:|---:|---:|---:|
| Prefix tokenization, embedding, cached screen scoring and top-16 sorting | 3,477 | 9.92 ms | 12.60 ms | 16.39 ms |
| Argument extraction with route supplied | 220 | 17.61 ms | 22.39 ms | 30.43 ms |

The harness pre-encodes all four screens, warms each component with 32 calls and measures elapsed time with `perf_counter_ns`. It repeats the same 1,159 prefixes three times and 22 argument requests ten times. Percentiles use nearest rank. All raw winners, first-ranked controls and slot dictionaries matched the saved results. Repetitions measure runtime variation on fixed requests. They add no independent accuracy evidence.

Startup, screen capture, speech, JSON handling, action scoring, confirmation and execution are outside these timers. Adding the medians would give a misleading estimate of voice-to-action latency. On a Mac, separately measure audio capture to committed word, committed word to proposal, and proposal to verified UI change. Report cold and warm distributions with hardware, device, policy and sample counts.

```bash
bash lab latency --threads 2 --out results/mac-cpu.json
bash lab pair --ids ch17 ch18 ch19 ch20 --out results/mac-negations.json
```

[Reference timings](results/latency-cpu.json) · [CPU package constraints](integration/cpu-constraints.txt) · [Test workflow](.github/workflows/checks.yml)

## Reproduce, evaluate and improve

Run these commands from the checkout. The small training jobs download the pinned MiniLM base on first use. They require no paid teacher calls.

```bash
bash lab build
bash lab train
bash lab eval --gate runs/gate --out results/my-gate.json
bash lab compare results/released-gate.json results/my-gate.json --out results/my-changes.json
bash lab review results/released-gate.json results/my-gate.json --out results/my-review.html
bash lab slots --fit --model runs/slots --out results/my-slots.json
bash lab prepare --gate runs/gate --out runs/examples
open results/my-review.html
```

Use a fresh `OUT` for a different gate run and a fresh `--model` folder for slot training. The gate can resume an interrupted local run from `last/` with the same inputs. The downloadable weights only contain the selected inference state. Use `bash lab smoke` to exercise the larger training sequence on tiny random models. For BF16 CUDA training or experimental MPS settings see [the compute guide](GUIDE.md#7-train-your-own-2b-adapter-when-compute-is-available).

### Write an evaluation

Each line defines one command. Target IDs must exist on the specified screen. Slot values must be verbatim word spans. An optional `fire_at` is the earliest safe one-based word count. Omit it to require the entire step.

```bash
mkdir -p private
bash lab cases list --screen finder --find search
cat > private/eval.jsonl <<'JSONL'
{"id":"mine01","screen":"finder","text":"can you find the file called winter plans","target":"route:finder.search","slots":{"query":"winter plans"},"tag":"files"}
{"id":"mine02","screen":"finder","text":"do not open my mail now","target":"none","tag":"negation"}
{"id":"mine03","screen":"finder","text":"bring up notes for a second","target":"app:Notes","fire_at":3,"tag":"timing"}
JSONL
bash lab cases compile --labels private/eval.jsonl --out private/test
bash lab eval --data private/test --gate released --out private/base.json
bash lab eval --data private/test --gate checkpoints/massive-gate --out private/new.json
bash lab compare private/base.json private/new.json --strict
```

Strict comparison exits nonzero on any lost case or new risk flag. It checks case identity, input text, labels and evaluation mode. Use a fixed policy when comparing pairs. Review errors by app, action tier, negation and argument length. For a speech comparison, record each case with `bash lab cases record` and replay the committed transcripts as described in [the guide](GUIDE.md#6-evaluate-real-speech).

### Before enabling Mac execution

1. **Collect state-specific labels.** Capture clean screens in a disposable account. Separate training and test sessions, speakers, screen states and paraphrase families. Check that the intended control is available before blaming retrieval.
2. **Test the full decision path.** Include changed intent, negation, idle audio, ambiguous targets and long dictation. Track premature actions, false actions per hour, missed confirmations, exact slots and failed postconditions. Freeze a new holdout before tuning.
3. **Calibrate a matched pair.** Use only development labels to select cutoffs. Test the fitted gate, adapter, extractor and policy together. Preserve the baseline for rollback.
4. **Start with dry runs.** `bash lab dry` needs Accessibility. `bash lab voice` also needs Microphone. The UI in `bash lab show` can switch into execution mode. Use the terminal dry run for evaluation. Only try real changes on disposable data after reviewing [the execution safeguards](GUIDE.md#3-try-it-against-the-actual-mac).

The GitHub workflow checks the CPU environment, rebuilt corpus, project tests and selected dependency tests on pushes to main and pull requests. Manual runs can also download the model release and run `lab verify`. These tests do not cover Apple GPU support, microphone behavior or live OS side effects.

## Artifact map

| Path | Contents |
|---|---|
| [Model release](https://github.com/rafeyrana/hands-free/releases/tag/v0.1.0) | `hands-free-models.zip`, 167,372,053 bytes, plus its SHA-256 sidecar |
| [checkpoints](checkpoints) | Tensor hashes, tokenizer, model configs, training curves, split IDs and action sampler outputs |
| [corpus](corpus) and [evals](evals) | English source data, provenance, manifest and 32 Mac test cases |
| [results](results) | Saved predictions, comparisons, speech aggregates, timing report and offline HTML review |
| [integration](integration) | Dependency installation, restore, calibration bridge and Mac patch |
| [GUIDE.md](GUIDE.md) and [TECHNICAL.md](TECHNICAL.md) | Operational recipes, data collection and advanced training |
| [NOTICE.md](NOTICE.md) and [LICENSE](LICENSE) | Model, dataset and project terms |

Keep captures, recordings, generated private evaluations and credentials outside Git. The archive excludes third-party baseline weights, source checkouts, private audio and Mac state. Review the individual dataset and model licenses before redistribution or commercial use.
