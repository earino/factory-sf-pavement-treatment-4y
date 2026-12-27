---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-e3ef392382fe39e1**

[Dataset website](https://earino.github.io/factory-sf-pavement-treatment-4y/versions/v-e3ef392382fe39e1/) · [GitHub release](https://github.com/earino/factory-sf-pavement-treatment-4y/releases/tag/v-e3ef392382fe39e1) · [Hugging Face](https://huggingface.co/datasets/earino/factory-sf-pavement-treatment-4y/tree/v-e3ef392382fe39e1) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: 193b26d187367d770d7ade96be728b59b5dd858199aaa038678667f458849095
<!-- /dataset-factory:links -->

# Will a San Francisco street segment receive full resurfacing within four years? Forward treatment prediction from historical pavement condition surveys

Will a San Francisco street segment receive a full curb-to-curb resurfacing treatment within four years of its pavement condition survey?

Derived from San Francisco Public Works (DataSF). This is not its official product.

Prediction time: The date of the segment pavement condition survey that opens the row, after that survey score and Line geometry are recorded; shipped as survey_date. Current-survey fields come from that survey record; segment Survey history uses only Survey records dated strictly before that survey date; Treatment history for train rows uses Treatment records strictly before the survey date, and for eval and holdout rows only Treatment records dated before the training window end 2016-01-01, so no scored labels enter the features.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.7669642949155471,
    "brier": 0.1312615011663103
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.14533504883229198
  },
  "calendar_identity": {
    "auc": 0.5192757817290804,
    "brier": 0.19180093820400174
  }
}
```

## Limitations

- Current-vintage retrospective extract from a continuously updated historical file; dates and scores may have been revised after the original survey and do not prove historical operational availability.
- The label is an administrative treatment decision shaped by budget, project bundling, and policy, not a purely physical deterioration outcome.
- Treatment records may represent multi-segment projects, inducing correlation across segment rows; one row per CNN reduces but does not eliminate this.
- Coverage is limited to San Francisco street segments; no national or territorial generalization.
- The file contains duplicate rows, case-variant street names, and point/intersection records; construction must dedupe and filter to non-null Line geometry.
- Four-year labels are right-censored for decision surveys near the end of the file; decision dates after 2021-12-31 are excluded.
- No pavement structure, traffic-loading, construction-history, or cost fields are available, limiting feature richness.
- PDDL 1.0 covers the publisher's rights only; third-party rights are not cleared. DataSF terms disclaim warranties and defer to dataset-specific terms.
- The publisher provides no suggested citation; the citation shown is a standard source citation.
- No full-row availability ledger exists; training label timing is unverified, so no historical forecasting protocol is claimed.
- Access is declared isolated_rows to mean independent per-row scoring from each row's own prediction-time feature vector, not entity isolation. The retained run has 12,918 of 12,939 segment numbers appearing at different survey dates in more than one split, and 2,812 Treatment events are positive labels in more than one split, so split metrics are not independent and effective sample size is below the row count.
- The label is an administrative treatment decision shaped by budget, project bundling and policy, not a purely physical deterioration outcome.
- The construction unit is the segment survey, not the segment: about 110,626 rows for 12,939 segment numbers, roughly 8.5 rows per segment, so rows are correlated within segment; Treatment records may also represent multi-segment projects.
- The file contains duplicate rows, case-variant street names and point or intersection records; construction dedupes exact records, resolves repeated segment-date pairs deterministically, and excludes decision rows whose geometry does not parse as a segment line.
- Four-year outcome windows are right-censored near the end of the source vintage; decision rows with no observed treatment whose window extends past the latest dated Survey or Treatment record are excluded rather than labeled 0, so scored rows skew toward earlier decision dates inside each split.
- The latest dated event in the current file is used as a recording-completeness proxy; the publisher does not document it, so a treatment recorded later but dated earlier than that frontier cannot be detected.
- The publisher documents pci_change_date as the date the condition score was last updated; construction uses it as both the decision survey date and the Treatment event date, so boundary cases near the four-year horizon may be classified differently than a true physical-event date would give.
- The historical resource describes the event type only generically; the full curb-to-curb resurfacing reading follows the publisher's current pavement dataset dictionary rather than the historical page, and that definition is an interpretation of an administrative event code.
- No pavement structure, traffic-loading, construction-history or cost fields are available, limiting feature richness.
- PDDL 1.0 covers the publisher rights only; third-party rights are not cleared. DataSF terms disclaim warranties and defer to dataset-specific terms.
- No separate missing-indicator column is declared for years_since_last_treatment or prior_pci_score; missing prior history remains null rather than zero.
- Prior-treatment features for eval and holdout rows are restricted to Treatment records dated before the training window end 2016-01-01. This prevents scored labels from entering features but makes those features stale relative to the row date.
- Discovery-phase metadata estimated one row per segment and 10,000-19,000 rows; the measured unit is one row per segment survey, about 110,626 rows for 12,939 segment numbers, so the one-row-per-segment and independence claims are superseded and not used.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
