# What runs, what learns and where to improve it

## Following one request

Suppose Finder has focus and someone says “find files called summer budget.” The Mac reader produces a list of actionable items through Accessibility, menus, installed apps, system functions and app-specific routes. Each has an ID, a rendered label, a reversibility tier and any argument names. The OS handle used to actually click is separate. The model gets the text list. Without a search route or an equivalent control in that list, no increase in model accuracy can produce the intended click. Measure candidate availability first.

1. **Hear the words.** The released Earlybird model takes short chunks of mono 16 kHz audio. It refines a hypothesis as it hears speech. The commit policy uses stability, confidence and pause information to decide which words to pass on. Speculative words can be wrong. Measure the committed stream separately from the final transcript. See opendive/fastcu/live/voice.py in the dependency cache.
2. **Rank the screen.** Kinglet's gate encodes all screen options once and reuses those vectors. After every word it embeds the pending prefix. Its logits are the normalized dot products divided by a learned temperature. It includes three special answers alongside actions. They mean wait, defer to reasoning, or no listed action. In the local preview the wait gaps for the Finder example were 8.66, 3.56, 2.47, −0.51 and −1.05. After “summer” it already favored search, while “budget” was still coming. This is why ranking alone cannot decide when to act.
3. **Decide when to ask the action model.** The gate opens when wait logit minus best candidate logit is at most θ. It passes a shortlist, usually 16 items. The action model examines the words and candidates together. It is LiquidAI d1-2B, about 1.9 billion parameters, with a rank-16 LoRA adapter. It scores the options in a forward pass. The one-step model does not have to generate a script, stream arguments as JSON or guess a pixel position.
4. **Decide when to act.** Find the best answer excluding wait. A candidate may be proposed mid-command only when log P(candidate) minus log P(wait) exceeds τ. Otherwise continue listening. At a known boundary the system asks the action model even when the gate is closed. A very weak forced choice below the end floor becomes no action. The live app also handles connectives and remaining words. A shortcut can open a named app on an exact match. Our paired evaluator is deliberately one step with this shortcut off by default.
5. **Extract arguments.** A second MiniLM processes the route and slot name along with the words. It scores start and end positions and selects valid nonoverlapping spans up to 40 words. For this example the right query is “summer budget.” Returning “summer” would get credit on an ID-only benchmark and fail the arguments check.
6. **Apply policy and execute.** OpenDive resolves the ID on the current screen, checks app restrictions, asks for confirmation for final-tier actions, performs the OS operation and reads again. A refusal is a useful label. It does not automatically tell you what the right target was. To measure actual execution, specify a postcondition, e.g. Finder's search field contains exactly the intended query. A correct model prediction alone proves no OS effect.

The released system may invoke a separate multi-step adapter or optional online services. The lab's launchers start with local model selection and disable goal mode. Test on disposable data with explicit intent and action restrictions. In particular, ask for confirmation before sending, deleting or making financial changes.

## Training design

The primary training flow first fits a gate on text prefixes and a list of available options. It then builds training examples using that gate and adapts a larger option scorer via LoRA. The training set in this project combines MASSIVE text with generated templates and example commands from an external dependency. The upstream private corpus is unavailable.

Each step becomes one training moment per word. By default the model must wait until the last word. An annotated fire_at can permit earlier decisions. For “open notes please,” fire_at 2 allows action or wait at “notes,” then requires the action at “please.” An alternate acceptable ID can handle a collision such as “open notes settings.” Treat all prefixes of one command as a group before splitting. The gate minimizes a multi-answer cross-entropy, equivalent to negative log probability assigned to the acceptable set. The action configuration can prefer acting once a prefix is clear.

| Part | Published training details | What this package does |
|---|---|---|
| Gate | About 61,000 word-level examples. Full MiniLM tuning with mean pooling, option limit 24 tokens, prefix limit 40, seed 13, 8,400-step schedule. The released best checkpoint is step 5,750. | Same architecture and full parameter updates with a smaller dataset and 180 updates. Encoder LR 3e−5, temperature LR 1e−3, 12 warmup updates, 16 moments from one screen per batch, final words weighted 3×. |
| Action | About 16.5M trainable parameters. Rank 16, alpha 32, dropout .05, frozen language base, projections in attention, convolution and feed-forward layers. Train on top 32 with gold inserted on misses, shuffled. Two epochs, 4 × 8 effective batch 32, LR 1e−4. The article describes 15,946 examples in a retraining experiment, 61% wait. Released metadata gives best step 1,400. | Real released model for evaluation. New training moments are ready. The full adapter run needs additional compute. Example counts from different training stages should not be combined. |
| Argument extractor | 6,647 examples, 7,327 individual slot rows, 380 dev examples in the released metadata. Seed 29, batch 16, eight epochs. | Independent CPU trainer using the supplied model class. Start/end cross-entropy over whitespace word boundaries, first matching reference occurrence for repeats. Much smaller set, no released synthetic augmentation pipeline. |
| Multi-step | About 6,900 labelled steps. Successful teacher episodes followed by teacher corrections on student trajectories. | Episode reader, training wrapper and upstream loop included. Needs independently labelled trajectories. |
| Speech | Moonshine streaming Tiny, vocabulary pruning, prefix and quantization-aware training. See below. | Released Earlybird weights, real audio evaluation, separate training recipe. No new speech training in this run. |

To keep the gate and action model compatible, train the gate first, freeze the selected checkpoint and use its shortlists. The action sampler selects every correct action opportunity, final none/handoff labels, waiting examples the gate passes and a seeded 15% sample of waits the gate suppresses. Prepare uses a development target of 98% recall. Threshold fitting later considers 95% and 98% and sweeps τ to maximize correct early actions under nominal dev budgets of 1%, 2% or 3% wrong early actions. These are development choices, not guarantees on new screens.

## A better dataset for your team

The local data loader in dataset.py selects English MASSIVE utterances from their original train and test partitions. It maps unambiguous-looking volume and music intents to Mac routes, some smart-home requests to none and selected questions to handoff. It discards ambiguous patterns and duplicates. It assigns one of four example screens, augments the available actions and uses the last word as the default safe point. These are weak labels. “Mute” and “unmute” can map to the same stateful toggle. The mapping is unsafe when the current mute state is unknown. Certain music commands can match several controls and room-light requests can resemble display commands. Audit them before extending this corpus. The build gives held-out text precedence when deduplicating. The screens are shared. The bundled test set is a development suite after looking at results.

A practical first collection target, adjustable to your product:

* Pick three frequently used apps, ten clean states per app and ten requests per state. Include multiple valid ways to act. Ask a second person to label them without seeing the first answers. If there is disagreement, inspect whether the right candidate was present and whether both actions should be acceptable.
* Add around 100 negatives and corrections. Include leading negations, “never mind,” changes of mind after an apparently complete command, similar menu labels, disabled elements, background conversation, empty audio and destructive-looking requests. Track accidental actions per hour on idle audio.
* Collect at least two spoken versions per test intent across several consenting speakers, microphones and noise conditions. Freeze an entire speaker, related wording families and screen states for transfer tests. Split by session before generating paraphrases. Use separate directories per speaker.
* Label route arguments at word boundaries. Include longer song titles, names, dates, initial polite words that belong inside dictation, punctuation and repeated words. These examples teach where a span ends. If two apps share a command, include both screens with the corresponding different labels.
* Before trusting a full calibration, grow to several thousand reviewed commands with enough correct dev end decisions. At a 10% dev share, 2,000 total examples can only reach 200 correct dev decisions at perfect accuracy. Hold back a second evaluation set that no developer sees during iteration.

When adding data from a public corpus, retain its original splits and source ID, license, speaker ID where available, mapping confidence and an audit sample. MASSIVE is useful for language diversity. It contains very little about the actual Mac controls. Real captures and corrections have higher value for those failures. LibriSpeech and People's Speech supply audio and transcripts for ASR. Neither supplies the correct Mac action. Avoid turning raw model predictions into labels.

## Optional audio reproduction

The separate speech check used one [SLURP test shard](https://huggingface.co/datasets/qmeeus/slurp/tree/91b0abfee2e735282967ee00d631d6d5f0fb7ff9). SLURP audio is CC BY-NC 4.0. Run this only for permitted noncommercial research. The commands below download about 340 MB. The script verifies the shard SHA-256 and matches reference text to MASSIVE. From 85 unique matches it selected 11 action examples and the first four each for none and handoff, ordered by SLURP ID, one recording per text. This convenience sample cannot estimate performance on your voice.

```bash
mkdir -p private
uv pip install --python .venv/bin/python duckdb
curl -fL 'https://huggingface.co/datasets/qmeeus/slurp/resolve/91b0abfee2e735282967ee00d631d6d5f0fb7ff9/data/test-00000-of-00002-252f381b70e1d25d.parquet' -o private/slurp.parquet
bash lab speech --slurp-test-parquet private/slurp.parquet --folder private/slurp --out private/asr.json
bash lab pair --speech private/asr.json --out private/audio-pair.json
bash lab pair --ids $(.venv/bin/python -c 'import json; print(" ".join(r["id"] for r in json.load(open("private/asr.json"))["rows"]))') --out private/text-pair.json
```

Here WER is total edit distance divided by reference word count after OpenDive speech normalization. A clip can have high WER and still map to the right intent. Score exact argument text as well. The bench command replays the committed words offline. It does not simulate the timing of a microphone or delayed responses. A wrong ASR transcript has no reliable word-for-word alignment to the labelled fire point. The early-action penalty is only evaluated for identical strings. Treat the other timing cases as unknown.

## If you want to train Earlybird as well

Use the training documentation under earlybird/README.md in the external cache. Use a separate environment. The training data is very large. Check storage, dataset access and licenses before collecting it. Use the project's locked dependencies in the external earlybird directory. The Python environment in the project root is for the Mac application.

```bash
source runtime.sh
project="$PWD"
cd "$HANDS_FREE_DEPS/earlybird"
uv sync --frozen
uv run python scripts/prep_real.py data/ls_clean_100 --source ls --split train_clean_100
uv run python scripts/prep_real.py data/ls_clean_360 --source ls --split train_clean_360
uv run python scripts/prep_real.py data/ls_other_500 --source ls --split train_other_500
uv run python scripts/prep_real.py data/ps_clean --source ps --split clean --hours 300
uv run python scripts/build_train_text.py data/text/train.txt 50000 15000
uv run python scripts/synth_kokoro.py data/kokoro_train --split train --text-file data/text/train.txt --n 65000 --flac --speeds 0.85,0.95,1.0,1.05,1.15,1.25 --voices af_alloy,af_aoede,af_bella,af_heart,af_jessica,af_kore,af_nicole,af_nova,af_river,af_sarah,af_sky,am_adam,am_echo,am_eric,am_fenrir,am_liam,am_onyx,am_puck,am_santa,bf_alice,bf_isabella,bf_lily,bm_daniel,bm_fable,bm_george,bm_lewis
cd "$project"
bash train_speech.sh
bash lab speech --model "$HANDS_FREE_DEPS/earlybird/runs/rebuild/export" --folder private/voice --out private/rebuilt-speech.json
```

The published sources report 960 hours of LibriSpeech, about 300 hours of People's Speech clean, and about 25 hours of synthetic Kokoro audio. The corpora use word timings. The real speech pipeline filters to exact agreement with a teacher transcript. The 65,000-line synthetic source recipe can produce more audio than the paper used. Match the mixture and audit the manifests before training. The reference word table contained 19,007 tokens after pruning. Your inventory will vary. The rebuild script derives its vocabulary from the supplied training manifests only, uses tied input weights, and runs four GPU stages. The first 10k updates train streaming cuts on the real sets. The next 20k train anticipation with two continuation words. Then 5k updates add padding and 5k train 4-bit quantization. The export packs the front end at 8 bits and trims the tokenizer. This is a reconstruction from the paper and training scripts, untested on GPU. For a first implementation use the released checkpoint. Do not launch the cloud helper scripts for a local run.

## Optional generation and multi-step learning

Our build uses no teacher calls. To test the generator with a scripted stand-in run the following from the root in a fresh output directory.

```bash
source runtime.sh
project="$PWD"
(cd "$HANDS_FREE_DEPS/kinglet-training" && "$project/.venv/bin/python" -m tests.datagen_dry_run "$project/runs/datagen")
```

For a real teacher use the three-pass recipe under kinglet-training/README.md in the external cache after reviewing kinglet/datagen/teacher.py. It can send screen labels and commands to Amazon Bedrock and incur costs. Use only sanitized screens, separate test commands and approved models. Configure KINGLET_DATAGEN_MODELS and KINGLET_DATAGEN_PRICES, dense apps and a provider budget. This route is optional. Human labels and the local compiler are enough to start.

To learn multi-step goals, collect successful teacher episodes, then supervised corrections for each visited state in student episodes. Record task ID, screen, observed action, teacher label, completion status and outcome, following kinglet-training/kinglet/multistep/record.py in the external cache. The loop requires capture and execute callbacks. The original practice episodes are unavailable. Review actual state changes and false completion claims. Keep whole tasks out of training. A reviewed episode folder contains episodes.jsonl and contexts.jsonl.

```bash
RUNS=runs/pair GOAL=runs/goals bash lab goals private/teacher private/corrections
```

This optional CUDA training starts from your one-step adapter, mixes in one-step examples and uses a task-level dev split. It requires a real one-step checkpoint. It does not start a Mac agent or invoke a teacher. The practice episodes and optional cloud reasoning path are outside the verified run.

## Reproducibility

The [source manifest](NOTICE.md) links the exact code and models. The CPU reference environment used Python 3.12.14, PyTorch 2.16.0+cpu, torchvision 0.29.2+cpu, transformers 5.27.1 and peft 0.22.0. CPU batches, MPS kernels and future dependencies can change near-tied scores. Record dependency versions, hardware, run hashes, dev scores, thresholds, test set hash and seeds with each run. Use the same operators and evaluator to compare. Before shipping, measure actual latency from speech start, last identifying word and end of speech to the verified effect, including p50 and p95. Report wrong and premature triggers, duplicate actions, no-ops, confirmation burden, handoffs, exact arguments and completion by app and speaker.
