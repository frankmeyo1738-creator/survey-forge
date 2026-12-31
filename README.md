# Survey Forge

Survey Forge generates **synthetic survey paradata** with controllable quality-issue labels. It is meant for research on survey data quality detection: you get interview-level records, question-level timing and navigation traces, and clear labels that can be used in supervised machine-learning experiments.

Clean interviews are simulated from a small household questionnaire. Five issue types are then injected at configurable rates.

## What it produces

Each run writes:

| File | Contents |
| --- | --- |
| `interviews.parquet` / `interviews.csv` | One row per interview |
| `questions.parquet` / `questions.csv` | One row per interview × question |
| `metadata.json` | Generation parameters, realized issue rates, label definitions, and the questionnaire |

Issue rates are independent. An interview can be clean, carry one issue, or carry several.

## Install

Python 3.9+ is required.

```bash
cd "Survey Forge"
python3 -m pip install -e .
```

Dependencies are `numpy`, `pandas`, and `pyarrow`.

## Quickstart

Generate the default 500-interview sample:

```bash
python examples/generate_sample.py
```

That writes files to `examples/output/`. Validate the sample with:

```bash
python examples/validate_sample.py
```

After installing the package, the same default sample can be generated from the command line:

```bash
survey-forge --output examples/output
```

Run a simple interview-level baseline benchmark with:

```bash
python examples/baseline_benchmark.py
```

The benchmark compares a threshold rule with logistic regression and reports precision, recall, F1, and PR-AUC. If `scikit-learn` is installed (`python3 -m pip install -e ".[benchmark]"`), a decision tree is included as well.

From Python:

```python
from survey_forge import GenerationConfig, SurveyForge

config = GenerationConfig(
    n_interviews=500,
    seed=42,
    speeding_rate=0.10,
    straightlining_rate=0.08,
    fabricated_timing_rate=0.07,
    navigation_anomaly_rate=0.08,
    gps_clustering_rate=0.06,
    difficulty=1.0,
)
dataset = SurveyForge(config).generate_and_save("output")

print(dataset.interviews.head())
print(dataset.questions.head())
```

A shorter helper is also available:

```python
from survey_forge import generate_dataset

dataset = generate_dataset("output", n_interviews=200, speeding_rate=0.20)
```

`GenerationConfig` and `SurveyForge` keep the same interface as v0.1. New fields such as `gps_clustering_rate` have defaults, so existing call sites continue to work.

## How to control issue rates

Set these fields on `GenerationConfig` (each is a probability between 0 and 1):

| Parameter | Default | Issue |
| --- | --- | --- |
| `speeding_rate` | 0.10 | Implausibly short response times on a block of questions |
| `straightlining_rate` | 0.08 | Identical Likert answers across a battery |
| `fabricated_timing_rate` | 0.07 | Timing that looks filled in after the fact |
| `navigation_anomaly_rate` | 0.08 | Excessive backs, skips, or response changes |
| `gps_clustering_rate` | 0.06 | Interview GPS snapped to an enumerator depot |

Other useful controls:

- `n_interviews`, `n_enumerators`, `seed`
- `difficulty` (default `1.0`): `1.0` keeps the current issue severity; lower values in `(0, 1]` make speeding, fabricated timing, GPS clustering, and navigation anomalies subtler
- `fieldwork_start`, `fieldwork_days`
- `write_csv`, `write_parquet`

Set a rate to `0.0` to disable that issue. Set all five to `0.0` to generate a clean baseline dataset. Existing call sites that omit `difficulty` keep the v0.2 behavior.

## How issues are injected

Generation has two stages.

**1. Clean interview.** Each interview is assigned an enumerator, sample cluster, respondent, start time, and household GPS. Answers come from a small respondent model: age, education, employment, occupation, and income are correlated; Likert items vary around a latent attitude plus an item offset; assets depend on income. Clean item times are drawn from a truncated lognormal whose median sits near the item's base time. Each enumerator has a mild stable pace, and each interview adds a small day-of pace shift.

**2. Independent issue draws.** After the clean interview exists, each issue is assigned with its own Bernoulli probability. An interview can receive several issues. Injectors then edit the clean record:

- **Speeding.** A contiguous block of asked questions is compressed to times well below a plausible floor. Answers stay in place, so the interview still has responses; they were just captured too quickly. Those question rows are labeled `is_speeding=True`.
- **Straightlining.** Clean batteries already contain differentiated Likert answers. One or both batteries (`Q07`–`Q11` satisfaction, `Q12`–`Q15` trust) are then overwritten with a single repeated value: either the respondent's first battery answer or a common satisficing choice (`1`, `3`, or `5`). Battery items are labeled `is_straightlining=True`.
- **Fabricated / inconsistent timing.** One of three patterns is applied: nearly identical item times, a reported duration that does not match the sum of item times, or an end timestamp that does not match start + duration.
- **Navigation anomalies.** A few asked items receive excessive backs, skips, or answer changes, and extra time is added to those items.
- **GPS clustering.** Flagged interviews have their coordinates replaced with an enumerator-specific depot plus tiny jitter. Clean interviews keep household GPS that varies within the sample cluster. This is an interview-level issue: it sets `has_gps_clustering` and does not add a question-level flag.

Unless fabricated timing is also present, interview duration and end time are recomputed from the edited question times so the remaining timing issues stay internally consistent. If speeding and fabricated timing co-occur, speeding times are preserved and the interview-level clock inconsistency is reapplied.

## Interview fields

| Field | Description |
| --- | --- |
| `interview_id` | Interview identifier (`I00001`, …) |
| `enumerator_id` | Enumerator identifier (`E001`, …) |
| `cluster_id` | Synthetic sample cluster |
| `total_duration_sec` | Reported interview length in seconds |
| `start_timestamp` | Interview start time |
| `end_timestamp` | Interview end time |
| `gps_lat`, `gps_lon` | Interview GPS coordinates |
| `device_type` | `android_phone`, `android_tablet`, or `ios_phone` |
| `n_questions_asked` | Number of items actually administered |
| `is_clean` | `True` if none of the five issues were injected |
| `quality_issue_types` | Pipe-separated issue names, or empty if clean |
| `has_speeding` | Multi-hot label for speeding |
| `has_straightlining` | Multi-hot label for straightlining |
| `has_fabricated_timing` | Multi-hot label for fabricated timing |
| `has_navigation_anomaly` | Multi-hot label for navigation anomalies |
| `has_gps_clustering` | Multi-hot label for GPS clustering |

## Question-level fields

| Field | Description |
| --- | --- |
| `interview_id` | Parent interview |
| `question_id` | Item identifier (`Q01` … `Q18`) |
| `section` | Questionnaire section |
| `qtype` | Item type (`consent`, `single`, `likert`, `numeric`, `multi`, `open`) |
| `battery_id` | Likert battery name, if any |
| `asked` | `False` when skip logic omitted the item |
| `time_spent_sec` | Seconds spent on the item |
| `response_pattern` | Recorded answer (`3`, `yes`, `phone\|tv`, …) |
| `navigation_events` | Compact string: `backs=…;skips=…;changes=…` |
| `n_backs`, `n_skips`, `n_changes` | Parsed navigation counts |
| `is_speeding` | Item time was shortened by speeding |
| `is_straightlining` | Item belongs to a straightlined battery |
| `is_fabricated_timing` | Item belongs to an interview with fabricated timing |
| `is_navigation_anomaly` | Item has anomalous navigation |
| `is_question_clean` | `True` if none of the question-level flags are set |

Skipped-by-design rows (`asked=False`) are kept so the question table stays rectangular. They are not used as issue targets. GPS clustering is interview-level only.

## Package layout

```
src/survey_forge/
  config.py          Generation parameters
  questionnaire.py   Default instrument
  responses.py       Clean answer model
  baseline.py        Clean interview simulation
  issues.py          Five issue injectors
  labels.py          Label names and definitions
  generator.py       Orchestration
  export.py          Parquet / CSV / metadata
examples/
  generate_sample.py
  validate_sample.py
  baseline_benchmark.py
```

## Tests

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest
```

GitHub Actions runs the same pytest suite on push and pull request.

## Citation

If you use Survey Forge in research, a report, or a software project, please cite:

```bibtex
@software{meyo2026surveyforge,
  author = {Meyo, Frank},
  title = {Survey Forge: Synthetic Survey Paradata Generator with Controllable Quality-Issue Labels},
  year = {2026},
  url = {https://github.com/frankmeyo1738-creator/survey-forge},
  version = {0.3.0}
}
```
