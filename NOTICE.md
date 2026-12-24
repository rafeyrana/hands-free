# Licenses and provenance

The project-specific code is distributed under Apache 2.0 in [LICENSE](LICENSE). Other works retain their respective licenses.

## Experimental models

The gate and argument extractor are separate modifications of [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) under Apache 2.0. Both encoders were fine-tuned here. A learned temperature was added to the gate and a span prediction head to the argument model. The tokenizer is from MiniLM. The separate model archive includes the license and this notice. Scores and limitations are documented in results/REPORT.md.

## Text and speech

The English portion of [MASSIVE 1.1](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz) comes from Amazon and FitzGerald et al. The source tarball SHA-256 is `4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577`. It includes text from SLURP by Bastianelli et al. See [citations](corpus/massive/CITATION.md), [notice](corpus/massive/NOTICE.md) and [CC BY 4.0](corpus/massive/LICENSE). The data pipeline filters English commands, deduplicates utterances, assigns example screens, infers weak action and argument labels, and generates word-level training examples. The experimental predictions and mappings are our own.

SLURP recordings were used for a separate noncommercial research evaluation. The audio is CC BY-NC 4.0. See [terms](legal/slurp_license.txt). Only aggregate metrics, outcomes, and command identifiers are included for that speech run. Neither model was trained on those recordings.

## External components

Setup installs Kinglet training, OpenDive and Earlybird as third-party dependencies outside this repository. The exact revisions and GitHub project identifiers are recorded in integration/bootstrap.py. It prints each resolved source and retains each dependency’s MIT license, copyrights and additional notices in the local dependency cache. The Mac adapter adds a dry-run calibration option and patches a test fixture there. Source trees, app artwork, upstream example datasets, baseline models and release bundles are excluded from this distribution. Keep all corresponding license and copyright notices if redistributing any installed dependency or example data.

The optional [LiquidAI d1-2B](https://huggingface.co/LiquidAI/d1-2B/tree/8d1a2371d74692795ed438fef5c425f2978c80f0) and action adapters are subject to the [LFM Open License v1.0](legal/LICENSE.lfm). Commercial use by organizations at or above USD 10 million annual revenue requires separate permission. Review the applicable terms before deployment.
