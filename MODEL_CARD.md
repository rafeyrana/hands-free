# Hands Free v0.1.0 model card

**Intended use** is offline, English-language research on one-step Mac commands, prefix timing, candidate retrieval and verbatim argument extraction. The downloadable models produce uncalibrated proposals. They have no authority to act. Do not feed their raw output to a click, type, send or delete API.

[Release files](https://github.com/rafeyrana/hands-free/releases/tag/v0.1.0) · [Inference protocol](README.md#local-inference-interface) · [Detailed results](results/REPORT.md) · [Data and model terms](NOTICE.md)

## Identity and lineage

Both networks start from [all-MiniLM-L6-v2 at 1110a243](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41). Each encoder was fine-tuned independently. The tokenizer and configuration come from Git. Loading the gate uses a strict state-dictionary replacement. The span encoder's tuned parameters never become the gate's inference weights.

| Property | Gate | Span model |
|---|---|---|
| Parameters | 22,713,217 | 22,713,986 |
| Inputs | Pending English words, ordered screen controls and three fixed answers | Chosen route, slot description and English text |
| Output | Logits over this screen and fixed answers | Start and end scores mapped to word boundaries |
| Constraints | 40 query and 24 option tokens | 128 tokens for the pair, spans up to 40 words |
| Training | 180 updates, seed 13, full encoder and log scale | Eight epochs, seed 29, full encoder and two-output head |
| Selection | Minimum validation loss at update 180 | Minimum validation loss at epoch 8 |
| Saved state | [Config and metrics](checkpoints/massive-gate/best) | [Config, tokenizer and metrics](checkpoints/slots) |

| File restored from `hands-free-models.zip` | Bytes |
|---|---:|
| `checkpoints/massive-gate/best/model.pt` | 90,889,171 |
| `checkpoints/slots/encoder/model.safetensors` | 90,864,192 |
| `checkpoints/slots/head.pt` | 4,877 |

Archive SHA-256 is `209bf782bd19887616a9346ee8b819e62bd5ed1d588dc550bd607fb492fee262`. Match the source tag and [tensor hashes](checkpoints/weights.json) before loading. The weights include no optimizer, speech recognizer, action adapter or language model base for d1-2B. Use `bash lab verify` to check tensor and metadata digests, split assignments, selected action examples, all gate decisions and known-route span outputs.

## Data and evaluation

The 1,449-command pool combines 697 filtered Amazon MASSIVE en-US training utterances with 685 template examples and 67 dependency examples. A deterministic command split produces 1,304 train and 145 validation examples. The gate sampled 2,880 prefix positions with repetition possible. The span trainer used only the 130 training and 14 validation rows with slot targets. Neither network learned from audio.

The 205-case development benchmark combines 173 MASSIVE test examples with 32 authored Mac cases. Its four screens are shared across partitions. Forty utterances have high training-pool token overlap. The release contains a single run of each model. No random-seed variation, speaker-disjoint transfer, new-app performance or reliability under continuous use was measured.

* At the last word the gate placed the intended action first among controls on 51/55 cases. It picked the correct concrete action over all special answers on 39/55.
* The gate made four final concrete proposals on 150 none or handoff cases. Two involved negation. A raw proposal is unsafe as an execution rule.
* Known-route full argument accuracy was 17/22. Shortening dictation or losing the end of a title can change the meaning of an otherwise correct action.
* The 19-recording SLURP comparison used external baseline models only. The available speech results cannot be attributed to either model in this archive.

## Risks and operating limits

**Coverage.** The screen representation contains menu text and available actions. It can omit controls, confuse similar labels and lose state needed for toggles. Invalidate cached screens after UI changes. Evaluate inventory coverage separately from ranking.

**Language and timing.** English templates overrepresent regular phrasing. Test accents, microphones and code-switching on consented recordings. A later word can reverse a command. Track wrong early proposals separately from final-answer accuracy. Unknown words and long arguments deserve their own slices.

**Privacy.** Screen labels, slots and recordings can expose personal information. The JSON interface returns extracted text to its caller. Keep private cases and logs in ignored directories with restricted permissions. Use sanitized inputs for any external teacher. The offline checks make no teacher requests.

**Promotion.** Keep an untouched set grouped by session, speaker, task family and app state. Compare against the baseline using identical inputs and policy settings. Review every new harmful failure and test confirmation and cancellation on disposable documents. Fit thresholds on development data for the exact gate and action adapter under evaluation. Existing CPU timing measurements omit speech, policy and execution. Retain a known working baseline for rollback.
