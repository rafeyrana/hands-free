# Hands Free · Experimental results

**Recommendation.** Use the released Kinglet pair and released argument extractor in Show me mode as the baseline. The new MiniLM gate is a useful starting point for training a matched action adapter. It shows a regression on Mac-specific examples. A full text-versus-speech comparison also shows why your first data collection should include your own voice and screen states.

All measurements below were made on Linux with two CPU cores and 8 GiB of memory. No Mac actions took place. The [review page](review.html) contains every gate decision for both runs. Open it locally, choose Regressions and expand a command. [Setup and commands](../README.md) · [Technical notes](../TECHNICAL.md) · [Sources and terms](../NOTICE.md).

## 1. What worked on real recordings

We used the released Earlybird recognizer, Kinglet gate and action LoRA, Liquid d1-2B base in BF16, and the released text extractor. Each text and its speech version saw the same simulated screen. We used the careful policy, 16 candidates, and no app shortcut. A success requires the intended first selection and exact arguments, including abstentions and handoffs. The timing penalty is assessed only on identical input strings. For other audio this is an outcome comparison only.

| Outcome on the same 19 cases | Reference text | Committed speech |
|---|---:|---:|
| Correct ID or correct special answer | 17/19 | 11/19 |
| Also correct arguments and timing where comparable | **17/19** | **10/19** |
| Correct actionable commands with arguments | 11/11 | 7/11 |
| Correctly did nothing | 3/4 | 2/4 |
| Correctly requested handoff | 3/4 | 1/4 |
| Proposed a concrete action on none/handoff cases | 1/8 | 4/8 |

Earlybird made 50 edit errors on 100 normalized reference words in the committed stream. The final transcript had 52. Five transcripts matched exactly in each mode. Six of the ten correct speech decisions survived a transcription mismatch. Seven cases passed with text and failed with speech. Both versions incorrectly mapped “switch off the lights” to display sleep and missed the expected handoff for “how do i make a turkey.” These two examples also show the need to define the intended scope of the assistant.

The recordings were selected from one SLURP test shard based on text overlap with MASSIVE test and a category quota. This is a small diagnostic sample with no claim of representativeness. ASR and action selection ran sequentially on pre-recorded audio. There is no measured Mac latency, microphone performance or verified app state change here. The SLURP audio was used for research evaluation only. See [audio-summary.json](audio-summary.json) and [paired-text.json](paired-text.json).

## 2. Gate fine-tuning

The corpus has 1,449 development-pool commands including 697 filtered Amazon MASSIVE en-US examples, 67 upstream examples and 685 generated templates. Only 177 of the 697 MASSIVE examples map to a concrete Mac action. The rest mainly teach scope and abstention. The split by command, seed 13, yielded 1,304 training commands, including 627 MASSIVE examples, and 145 for validation. It expands to 6,926 training and 733 validation word prefixes. The optimizer sampled 16 moments per update for 180 updates. It did not make a full pass through all prefixes. All 22,713,217 gate parameters were trainable.

| Update | Development loss | Rank 1 on final actionable words |
|---|---:|---:|
| 0 | 3.07455 | 80.23% |
| 60 | 0.66171 | 88.37% |
| 120 | 0.47426 | 94.19% |
| 180, selected | 0.40679 | 97.67% |

The 205 evaluation commands consist of 173 filtered MASSIVE test utterances plus 32 additional authored cases. The labels are 55 concrete actions, 112 none and 38 handoff. Candidates come from the same four example screens with system and route overlays, 70 to 76 candidates each. No exact normalized command crossed the train/test boundary. Forty test commands had a high token-set overlap with at least one training or development command. The baseline model's private training set cannot be checked for overlap.

| Isolated gate metric | Released | Experimental |
|---|---:|---:|
| Correct candidate ranks first, ignoring the three special answers | 50/55 | 51/55 |
| Correct candidate appears in the top 16 | 55/55 | 55/55 |
| Final raw winner is acceptable, including special answers | 62/205 | 134/205 |
| Every prefix winner is acceptable | 43/205 | 80/205 |
| Final answer on the MASSIVE subset | 41/173 | 119/173 |
| Final answer on the Mac challenges | **21/32** | **15/32** |
| Mac challenges, rank 1 on actionable cases | 21/22 | 19/22 |
| Final answer excluding similar wording | 58/165 | 104/165 |
| Final action proposed on a non-action label, lower is better | 39/150 | 4/150 |

The raw gate winner is an internal diagnostic. The deployed system uses the wait margin and the action model for decisions. Treating 134/205 as Mac task accuracy would be wrong. Most of the improvement came from the public language subset. There were 87 gains and 15 regressions on individual final answers. The new gate still favored concrete actions for “don't delete this note” and “don't skip this song.” The [per-case changes](gate-changes.json) show eight new risk flags, including multiple flags on a case. They are simulated proposals.

As a targeted follow-up I replayed all four negated commands through the full released pair. It selected none on all four. This second check demonstrates the difference between a gate proposal and a complete decision. These four cases were chosen after inspecting errors, so they do not constitute an independent safety test. See [the four traces](paired-negations.json).

## 3. Timing, arguments and the next training job

We fitted gate activation cutoffs on development only. The held-out suite contains 1,159 prefixes, 67 at which an action was acceptable. Raising the recall target from 95% to 98% let through five more actionable prefixes for 107 more wake opportunities. End signals can still call the model independently.

| Target | θ | Valid action opportunities passed on test | All test prefixes passed |
|---|---:|---:|---:|
| 95% | 1.1854 | 60/67 | 141/1,159 |
| 98% | 2.9333 | 65/67 | 248/1,159 |

The [sampler](../checkpoints/action-examples/stats.json) selected 3,121 training moments and 264 validation moments. Another 733 prefix IDs cover every development word for calibration. Use `bash lab adapt` with DEVICE set on a capable machine. The sampler's θ alone is insufficient for a working 2B policy.

For arguments the new extractor trained on 130 span rows, with 14 development rows, over eight epochs. Epoch eight had the lowest development loss. With the correct route supplied, exact extraction was **17/22** versus **22/22** for the released extractor. Examples include shortening “please call me later” to “later” and dropping the last word of a song title. Long and ambiguous spans are a priority. See [the predictions](trained-slots.json).

## 4. Verification and limits

* 27 local tests, 45 Kinglet tests and 213 selected OpenDive tests passed. Four optional upstream tests skipped for unavailable local fixtures or weights in their expected paths. The calibration bridge also passed 12 setting combinations and rejected a nonfinite floor.
* The tiny CPU smoke test finished gate training, action sampling, 25 updates of tiny LoRA training, threshold fitting and end-to-end replay. It validates the training code path only. The three-round generator ran separately with scripted fake teachers. No paid model calls were made.
* Rebuilding the text splits reproduced the recorded file hashes. Re-evaluating both gates with the bundled MiniLM tokenizer and architecture reproduced the same metrics. The local preview ran with an empty Hub cache in offline mode after dependency installation.
* The full-size action model was used for real inference only. New d1 LoRA training, speech retraining, multi-step training, MPS, live Mac capture and real execution remain unverified. The historical benchmark and labels are private.
* Before deployment, test routine commands, negations and changing intent with your own voice, then check postconditions on a disposable Mac profile. Keep the original benchmark frozen. Tune using a development set and confirm the outcome on a second untouched test set.
