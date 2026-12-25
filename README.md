# Stratum

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/Agent%20interface-MCP-6B4FBB)](https://modelcontextprotocol.io/)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![Local-first](https://img.shields.io/badge/data-local--first-2E8B57)](#privacy-and-storage)

**Local-first tabular data analysis and machine learning for AI agents.**

Stratum is the main product here: an MCP server that lets an agent inspect CSVs,
audit modelling risks, split data, train models, validate them, score new rows,
track user decisions, and produce reports without handing raw data to a remote
service.

It ships with **MLProj**, a small modular statistical modelling library. Stratum
uses MLProj under the hood for model wrappers, tuning, scoring, feature
importance, and fitted artifacts; you can also use MLProj directly from Python.

**New here?** Follow [Quick Setup](#quick-setup) to install and try the included
example. Then connect an [MCP agent](#mcp-setup), or use the
[Python library](#direct-mlproj-usage) directly.

**Tags:** `Python` `MCP` `tabular ML` `statistical modeling` `scikit-learn`
`pandas` `local-first` `agent skills`

## What You Get

- Agent-facing MCP tools for profiling, drift, leakage, label quality, splitting,
  training, validation, prediction, export, and reporting.
- A two-way decision layer so the agent can pause for domain judgement, record the
  answer, and continue with session context intact.
- Local persistence for sessions, runs, decisions, journals, models, and data
  contracts.
- Provider-neutral optional LLM support for semantic feature engineering and
  explanation; everything else runs locally.
- Direct Python access to the underlying MLProj modelling API.

## Install

Stratum requires Python 3.12 or newer. For a guided install and first run,
follow [Quick Setup](#quick-setup). Optional model boosters and LLM providers
are not needed for the core workflow.

Smoke-check the MCP entrypoint:

```bash
stratum-mcp --help
stratum-mcp --version
```

For only the core ML library, install without extras:

```bash
python -m pip install -e .
```

The `stratum` extra installs the MCP adapter; the command-line workflow uses
the core dependencies. Optional model and analysis integrations are separate.
The `assurance` extra installs the recommended MLflow and Pandera providers;
it does not start a network server.

```bash
python -m pip install -e ".[catboost]"       # or .[lightgbm], .[xgboost]
python -m pip install -e ".[boosters]"       # all three optional boosters
python -m pip install -e ".[smote]"
python -m pip install -e ".[visualization]"
python -m pip install -e ".[stratum,llm-openai]"  # MCP plus OpenAI-backed tools
python -m pip install -e ".[stratum,assurance]"   # MCP plus MLflow and Pandera
python -m pip install -e ".[otlp-http]"           # optional OpenTelemetry HTTP/protobuf exporter
python -m pip install -e ".[otlp-grpc]"           # optional OpenTelemetry gRPC exporter
python -m pip install 'dvc>=3.9,<4'               # optional DVC lineage CLI
```

### Integration Status

| Integration | Install / status | What Stratum uses it for | Package license metadata |
| --- | --- | --- | --- |
| MLflow | `assurance` extra; constrained to `>=3.18,<4`; CI installs it | Run/artifact tracking and opt-in workflow traces. Local traces use MLflow's local SQLite store by default. | Apache-2.0 ([PyPI](https://pypi.org/project/mlflow/3.18.1/)) |
| Pandera | `assurance` extra; constrained to `>=0.36,<0.37`; CI installs it | Optional structural data-contract checks; unsupported or missing provider states remain explicit. | MIT ([PyPI](https://pypi.org/project/pandera/0.36.0/)) |
| DVC | Install the CLI separately; a dedicated CI job is configured to exercise the real CLI path | Read-only local repository and pipeline-lineage inspection. No pull, remote access, or pipeline execution. | Apache-2.0 ([PyPI](https://pypi.org/project/dvc/)) |
| OpenTelemetry OTLP destination | `otlp-http` or `otlp-grpc` extra; protocol-level receiver tests run in CI | Optional external trace export when explicitly configured. Phoenix server components are not bundled. | Apache-2.0 ([HTTP exporter](https://pypi.org/project/opentelemetry-exporter-otlp-proto-http/), [gRPC exporter](https://pypi.org/project/opentelemetry-exporter-otlp-proto-grpc/)) |
| Evidently, Great Expectations, Fairlearn, Giskard | Not integrated or included in extras | No Stratum capability is claimed for these providers. Use their own supported workflows until an integration is justified and tested. | Not reviewed as Stratum dependencies because they are not included. |

The table records integration scope, not a legal clearance or a complete
transitive dependency license audit. CI currently targets Python 3.12; the
assurance job is configured to test the resolver's MLflow and Pandera APIs and
both OTLP exporter protocols against local receivers, while the separate DVC
job checks the actual optional CLI. The receiver tests verify OTLP wire-level
delivery, not interoperability with a particular hosted observability vendor.
The local development environment may still report DVC runtime as
`not_assessed` until that job or another installed-CLI run succeeds.

The built-in `auto` model selection only uses models available in the current
environment. An explicitly selected optional model reports which extra to
install when its dependency is missing.

## Quick Setup

You need Git and Python 3.12 or newer. Open a terminal and run:

```bash
git clone https://github.com/VedMakes/Stratum.git
cd Stratum
python -m venv .venv
```

Activate the environment and install Stratum with its MCP support:

```bash
# macOS / Linux
source .venv/bin/activate
python -m pip install -e ".[stratum]"
```

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[stratum]"
```

Try profiling the included toy dataset:

```bash
stratum profile examples/churn.csv --target churn
```

The command prints JSON including a session ID (`sid`). This confirms the local
CLI and data access work. The example is synthetic and intentionally small; it
is for learning the workflow, not judging model quality. To run the test suite
as well, install the test extra and execute pytest:

Stratum detects common comma-, semicolon-, tab-, and pipe-delimited CSV files.
Keep quoted delimiters inside values properly quoted, as required by CSV.

```bash
python -m pip install -e ".[stratum,test]"
python -m pytest
```

## CLI Quickstart

The CLI provides direct local access to the same profiling, audit, split,
training, validation, reporting, and artifact workflows. This synthetic example
contains no real customer data and is intentionally tiny; its model metrics are
not evidence of useful generalization:

Run each step and copy the IDs printed in the JSON response into the next
command. First profile the data, then audit it using the returned `sid`:

```bash
stratum profile examples/churn.csv --target churn
stratum audit examples/churn.csv --target churn --sid PASTE_SID_HERE
```

Then make a stratified split. Use the resulting `sid` and `split_id` to train;
this ensures training uses the exact saved partitions:

```bash
stratum split examples/churn.csv --target churn --mode stratified --sid PASTE_SID_HERE
stratum train examples/churn.csv --target churn --model logistic_regression --task classification --sid PASTE_SID_HERE --split-id PASTE_SPLIT_ID_HERE --exclude-feature support_calls
stratum report --sid PASTE_SID_HERE --format html --output session-report.html
```

Replace each `PASTE_..._HERE` placeholder with the matching value from the
previous command's JSON. With only 32 synthetic rows, the holdout is tiny; do
not interpret its scores as evidence that a model will work on real data.
The example audit flags `support_calls` because it closely tracks the target
in this tiny fixture; the command excludes it for the demo. On real data,
review flagged features with domain knowledge rather than automatically
dropping them. Training runs a dataset-bound audit if one has not been saved;
high-confidence leakage/ID flags on selected features block fitting. An
explicit `--audit-mode exploratory` records `not_assessed` and warns that the
run may contain unreviewed features.

For monitoring against the immutable training-time feature summary saved with
the model, use:

```bash
stratum drift-current YOUR_MODEL_ID new_customers.csv --sid YOUR_SID
```

Or compare two explicit CSV files with `stratum drift reference.csv current.csv`.
Both drift commands accept `--psi-mild-threshold`,
`--psi-significant-threshold`, `--psi-high-threshold`, and
`--p-value-threshold`. Drift reports describe feature-distribution change, not
target/label shift or model performance. P-values are unadjusted for multiple
comparisons, and drift findings are prompts to investigate and validate on
labeled current data, not automatic retraining decisions. Older runs without a
stored training-time profile require an explicit reference CSV.

## MCP Setup

After installation, configure your MCP client to launch `stratum-mcp`:

```json
{
  "mcpServers": {
    "stratum": {
      "command": "stratum-mcp"
    }
  }
}
```

Config keys and file locations vary by MCP client. If the client cannot find
the command, use the absolute executable path shown below, reload the client,
and confirm Stratum's tools are listed. Begin with `stratum_profile` on a local
CSV, using the [Agent Workflow](#agent-workflow) as a guide.

Once connected, try asking your agent:

> Use Stratum to inspect `examples/churn.csv` and explain what it can tell me.
> This is a tiny synthetic example. Do not train a model unless I ask.

If the agent says the Stratum tools are unavailable, check that the MCP client
uses the same Python environment where you installed Stratum. You can avoid
PATH issues by setting `command` to the full path of `.venv/bin/stratum-mcp`
(macOS/Linux) or `.venv\Scripts\stratum-mcp.exe` (Windows), then restart the
client. MCP configuration formats differ, so use the client's own instructions
for where to put the JSON snippet.

The stdio setup is covered by a subprocess smoke test that initializes MCP,
lists the registered tools, calls `stratum_profile` on a temporary CSV, then
reads that session back through `stratum_status`. This checks transport,
serialization, and persistence without treating fixture data as a modeling
benchmark. Synchronous tool handlers run one at a time in a worker thread so
data/model work does not block MCP transport; a cancelled request does not
interrupt an in-progress write. CI runs the smoke test against the installed
package.

## Optional Agent Skill

The repository includes `skills/stratum-ml-workflow/SKILL.md`, a portable
Agent Skill that guides compatible agents through Stratum's existing tools,
decision gates, and evidence-based handoffs. It is optional and is not activated
automatically by `pip install`; the wheel includes it as a shareable resource.
Run `stratum skill` to locate the installed copy, then load
its directory using your agent's documented skill mechanism. In a source
checkout, the path is `skills/stratum-ml-workflow`. The skill does not replace
code-enforced guardrails.

If your client does not inherit the virtualenv `PATH`, use the absolute script
path instead, for example:

```json
{
  "mcpServers": {
    "stratum": {
      "command": "/path/to/Stratum/.venv/bin/stratum-mcp"
    }
  }
}
```

For isolated local runs:

```bash
export STRATUM_HOME=/tmp/stratum-home
export STRATUM_DB_PATH=/tmp/stratum-home/sessions.db
export MPLCONFIGDIR=/tmp/matplotlib
```

## Optional LLM Tools

Only `stratum_engineer` and `stratum_explain` use an LLM provider. All profiling,
auditing, splitting, training, validation, prediction, comparison, export, and
reporting tools are local.

Install a provider extra when you want LLM-backed feature ideas or narrative
explanations:

```bash
python -m pip install -e ".[llm-openai]"
# or
python -m pip install -e ".[llm-anthropic]"
```

Configure provider-neutral environment variables:

```bash
export STRATUM_LLM_PROVIDER=openai
export STRATUM_LLM_MODEL=your-model
export STRATUM_LLM_API_KEY=your-key
```

Provider-specific variables such as `OPENAI_API_KEY`, `OPENAI_MODEL`,
`ANTHROPIC_API_KEY`, and `ANTHROPIC_MODEL` are also accepted.

Configuring an LLM provider enables external transmission for only
`stratum_engineer` and `stratum_explain`. Engineering sends aggregate schema
statistics, anonymized target-class counts, the requested goal, prior aggregate
metrics and feature names, and minimized decision status. Explanation sends the
question, run metrics/parameters/features, and minimized decision status. Raw
rows, target labels, resolved-flag comments/reasoning, and data-derived error
trees are not included. Known sensitive column names, emails, SSNs, UUIDs, and
labeled identifiers are redacted, but heuristic redaction cannot recognize
every sensitive value. Review prompts before using an external provider and
follow that provider's data-handling policy. Session text is stored locally in
SQLite; on POSIX systems, the database file is restricted to the current OS user
(owner read/write). Multiple local MCP processes can share the database;
SQLite writer contention waits up to 15 seconds by default. Set
`STRATUM_SQLITE_BUSY_TIMEOUT_MS` to tune that wait. This is local SQLite
coordination, not a distributed database or high-availability deployment.

## Agent Workflow

1. For a new dataset, start with `stratum_profile` and keep its returned `sid`.
   Pass the target and concise analytical question as `target` and `goal` when
   known. The goal is stored locally as session context, not as a conversation
   transcript. For an existing session, call `stratum_status` with its `sid` or
   exact dataset path first. Status reads existing sessions and does not create
   one. Profiling the same file and target again reuses its latest session; pass
   `new_session=true` (CLI: `--new-session`) for a separate one.
   `stratum_sessions` (CLI: `stratum sessions`) lists recent sessions.
2. Audit data risks with `stratum_audit`, `stratum_leakage_deep`,
   `stratum_label_quality`, `stratum_join_check`, and `stratum_schema_check`.
   For join lineage, first profile the actual joined CSV, then call
   `stratum_join_check` with the source files plus that session's `sid` and
   `output_file`. Stratum recomputes the requested join and records whether its
   rows and columns match the training dataset; matched evidence is attached to
   training provenance, while changed source files or a mismatched output remain
   visible as such. This check does not decide whether a many-to-many join is
   appropriate for the domain.
   If the dataset is in a Git or DVC project, call `stratum_lineage` before
   training. It records the dataset digest, Git commit/worktree state, DVC
   metadata hashes, and local DVC status. DVC checks are read-only and do not
   access remotes; without the DVC CLI, DVC state remains explicitly
   `not_installed`/`not_assessed`.
   For a specific binary-outcome question, use `stratum_association` only after
   choosing the positive label and 1-10 relevant features. Numeric features use
   Cliff's delta; categorical features use Cramer's V. Results include
   bootstrap intervals, support, missing-row counts, and Benjamini-Hochberg
   adjusted p-values. These are observational associations, not causal effects
   or evidence that a feature is available at prediction time. The tool does
   not scan every column automatically.
4. `stratum_next_action` derives the next step from the session's saved audit,
   split, assurance, and run records, and returns a `next_call` with known
   arguments and the choices still needed. To hold training until the user
   agrees, record a blocking decision.
   Use `stratum_decisions`, `stratum_create_decision`, and
   `stratum_resolve_decision` when the agent needs user judgement.
   After a saved run, `stratum_recommend` can summarize evidence-linked next
   steps. Recommendations are not user decisions and never execute experiments;
   ask before changing features, metric, or evaluation protocol.
5. Choose a split with `stratum_split` (`random`, `stratified`, `group`,
   `temporal`, or `predefined`; temporal splits also support a row gap), then
   check contamination with `stratum_contamination`. Group splits keep groups
   disjoint and exclude the group column from model features. Predefined splits
   use a train/test assignment column and remove it from the saved partitions.
   For an explicit, auditable pre-training gate, create a dataset-bound plan
   with `stratum_assurance_plan`, recording feature availability as confirmed,
   rejected, or unknown from evidence rather than assumption. Then call
   `stratum_assurance_assess` with the persisted split ID. It executes the
   contract, label-quality, leakage, split-contamination, provenance, and
   blocking-decision checks. The `assurance` extra adds Pandera-backed
   structural validation; without it the provider check is explicitly recorded
   as `not_installed`/`not_assessed`, while the separate native contract check
   still reports its own result. `stratum_status` and `stratum_report` include
   assessments, findings, evidence references, provider execution state, and
   append-only invalidation records. A new spec version, changed
   assurance-relevant session decision, changed source fingerprint, or
   modified/missing saved split or changed assurance policy version makes
   affected assessments stale; historical
   findings and provider records are retained but cannot authorize training.
   Before assurance-mode training, Stratum compares the recorded Python,
   platform, NumPy, pandas, SciPy, and Pandera API/version identity with the
   current runtime; a change stales the assessment and requires reassessment.
   This runtime invalidation rule is part of assurance policy version `1.2.0`;
   older assessments are invalidated.
   `stratum_status` also checks the session source fingerprint and saved split
   checksums and returns `source_freshness`; missing or changed inputs stale
   affected planned/approved assessments before training is attempted.
   Status and report responses annotate each finding/provider/evidence record
   with its parent assessment state so historical `executed` provider work is
   not confused with current evidence. They also expose the latest recorded
   health checks for implemented adapters with timestamps; these verify the
   adapter API, not remote backend connectivity or live service health.
   A `ready_for_training` result authorizes only that
   dataset fingerprint and split; rejected or unlisted features are not used
   for the planned experiment. Findings remain visible and unresolved/high-risk
   conditions block training. This is a pre-training assessment, not a claim
   that a model has passed evaluation.
6. Pass the returned `split_id` and `sid` to `stratum_train` to train and
   evaluate on those exact saved partitions. Each split has unique persisted
   files and a manifest with source and partition checksums, so later splits do
   not invalidate earlier split IDs. In sessions with an assurance plan,
   training requires the matching ready assessment and its exact split ID;
   pass `experiment_id` when the session contains multiple plans. Sessions
   without an assurance plan keep the ordinary exploratory path. Training
   without a `split_id` retains a deterministic internal holdout and records
   its strategy. Tuning from group
   and temporal splits uses GroupKFold and TimeSeriesSplit respectively;
   an assurance spec may also declare an explicit `validation_plan` with
   `strategy: "time_series"`, `time_column`, `n_splits`, optional
   `gap_periods`, and a rationale. This applies chronological walk-forward CV
   inside the training partition and keeps equal timestamps in the same fold.
   `gap_periods` counts unique ordered time values; the plan is never inferred
   from the outer split. Its outer policy must be temporal or
   predefined, and assessment blocks it unless every training time precedes
   every test time. Missing, invalid, or insufficient
   time values stop training rather than silently switching to random CV.
   For a run with this plan, `stratum_stability` uses the saved walk-forward
   plan on the saved training partition only; the outer test set remains
   untouched. Stability defaults to the saved model-selection metric; an
   explicit `metric` argument overrides it and is recorded in the protocol.
   predefined splits reject exact row-value overlap across partitions. Training
   compares against a majority-prior classifier or mean-prediction regressor on
   the same holdout, and returns per-class scores, probability metrics when
   supported, and evaluation warnings. Validate with
   `stratum_validate`, investigate error slices with `stratum_segments`, compare
   task metrics across a selected column with `stratum_group_evaluation`, and
   estimate fold spread with `stratum_stability`. Group evaluation reports
   support thresholds and is descriptive, not a fairness or causal assessment.
   Training defaults to accuracy for classification and RMSE for regression,
   but refuses a severely imbalanced target (smallest class under a tenth of
   the largest) until a metric is passed explicitly;
   pass `metric` and optionally `metric_direction` to state another tuning
   objective. The chosen objective is saved separately from holdout metrics.
   With the `assurance` extra installed, new runs are logged to a local MLflow
   SQLite store and local artifact directory by default, while Stratum retains
   the existing local run/artifact path for compatibility. Without MLflow,
   training continues locally and records `not_installed`. Setting
   `STRATUM_MLFLOW_TRACKING_URI` opts into a configured tracking backend;
   `STRATUM_MLFLOW_ARTIFACT_ROOT` can select its artifact root. A remote URI
   receives the model artifact plus run metadata, so review that destination's
   data/privacy policy before configuring it. Tracking metadata includes a
   digest of the model/artifact identity and credential-stripped backend and
   artifact destination; it does not echo URI credentials. `stratum_status` and
   `stratum_report` expose the MLflow run and artifact references. If the local
   model file is missing or fails its hash check, Stratum can recover the
   recorded MLflow artifact only after its bytes match the saved provenance
   hash. MLflow HTTP request duration and retries can be tuned with its standard
   `MLFLOW_HTTP_REQUEST_TIMEOUT` and `MLFLOW_HTTP_REQUEST_MAX_RETRIES` settings;
   configure them for the latency and availability of a remote backend.
   Tracing is separate and **off by default**. After installing the `assurance`
   extra, set `STRATUM_TRACING_ENABLED=1` to create MLflow spans for MCP and CLI
   operations. Stratum records only tool names and allowlisted workflow IDs;
   it does not attach rows, prompts, feature values, tool inputs/outputs, or
   exception messages. Trace and span IDs are returned in `_stratum_trace` and
   linked into the session report. `submitted` means the span context was
   created; Stratum does not synchronously confirm remote persistence. Traces
   use the same configured MLflow tracking destination as run tracking, or its
   local SQLite store by default.
   If `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` is explicitly configured, install
   `.[otlp-http]` with `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf`, or
   `.[otlp-grpc]` with protocol `grpc`, and review that destination's data
   policy. MLflow's standard `MLFLOW_TRACE_ENABLE_OTLP_DUAL_EXPORT=true` option
   can be used when both MLflow and the configured OTLP destination should
   receive traces. Stratum does not install or bundle Phoenix.
   For a final evaluation claim, freeze the selected artifact with
   `stratum_freeze_candidate`, then call `stratum_validate` with
   `purpose="final"` on a separate, previously unused labeled dataset. Stratum
   records evaluation-set use and permits a final evaluation only once;
   reused data remains validation evidence, not an untouched final result.
   `stratum_status` and `stratum_report` expose the use ledger and freezes.
   The report also includes a typed claim register. It only supports baseline
   or run-to-run improvements when completed evaluation-use records match the
   dataset, target, metric, and exact split. Population generalization,
   temporal validity, subgroup adequacy, and production readiness remain
   `not_assessed` unless their distinct evidence requirements are met; this
   offline workflow does not infer them from a strong holdout score.
   Run and compare outputs include local training time and warm batch inference
   latency as hardware-dependent context, not as a combined model score.
   Stability evaluation reuses the saved split design:
   repeated stratified/group folds for IID/group data, or ordered walk-forward
   folds with the saved gap for temporal data. Predefined partitions are not
   randomly re-split.
   `stratum_status` returns a compact view of the 20 most recent runs and
   artifacts with totals; pass `detail=true` for full provenance and metadata.
   `stratum_profile` withholds the values of identifier-like, personal-data and
   high-cardinality columns unless `include_values=true` (CLI:
   `--include-values`) is passed.
   `stratum_predict` returns a preview of rows (10 when `output_path` is given,
   otherwise 100; `max_rows` allows up to 1000). For classifiers, choose
   `positive_label` and `threshold`; `output_columns` selects what the CSV
   contains. An existing file is replaced only with `overwrite=true`, and only
   when Stratum wrote it. `top_k` replaces `threshold` when you can only act on
   a fixed number of rows per file.
   `stratum_operating_point` chooses that rule for a binary model from
   out-of-fold probabilities on its training rows, never the holdout. Give one
   goal: `metric` (`positive_f1` or `balanced_accuracy`), `min_precision`, or
   `top_k`. It reports confusion counts, support, and the precision of picking
   rows at random. `stratum_validate` then reports the saved rule on new data,
   and `stratum_freeze_candidate` locks it. `stratum_predict` never applies it
   silently: pass the rule's values, or it warns that they differ. An exported
   script retrains the model and does not contain the rule.
7. Score new data with `stratum_predict`, monitor drift with
   `stratum_drift_current`, compare runs with `stratum_compare`, export with
   `stratum_export`, and summarize the trail with `stratum_report`.

Session tools such as `stratum_status` answer while a model is training. Other
tools run one at a time; beyond 16 waiting calls the server returns
`server_busy`. Two optional environment settings restrict the MCP server:
`STRATUM_WORKSPACE` limits path arguments to one folder, and
`STRATUM_MAX_INPUT_MB` rejects larger input files. Neither applies to the CLI.
A single MCP request over 10 MB is always dropped with `request_too_large`.

Blocking decisions must declare `safe_answers`. A recommendation is not a user
decision: only an answer explicitly listed as safe clears the workflow gate.
Unknown, deferred, and unsafe answers remain visible and keep training,
prediction, and export blocked until the decision is safely resolved.

## MCP Tool Map

Session and decision tools:

- `stratum_capabilities`
- `stratum_status`
- `stratum_sessions`
- `stratum_next_action`
- `stratum_create_decision`
- `stratum_decisions`
- `stratum_resolve_decision`
- `stratum_log_event`
- `stratum_journal`

Data and guardrail tools:

- `stratum_profile`
- `stratum_schema_check`
- `stratum_split`
- `stratum_drift`
- `stratum_drift_current`
- `stratum_audit`
- `stratum_assurance_plan`
- `stratum_assurance_assess`
- `stratum_leakage_deep`
- `stratum_label_quality`
- `stratum_contamination`
- `stratum_join_check`
- `stratum_lineage`

Modelling and analysis tools:

- `stratum_engineer`
- `stratum_association`
- `stratum_recommend`
- `stratum_train`
- `stratum_validate`
- `stratum_freeze_candidate`
- `stratum_segments`
- `stratum_group_evaluation`
- `stratum_stability`
- `stratum_operating_point`
- `stratum_predict`
- `stratum_explain`
- `stratum_compare`
- `stratum_export`
- `stratum_report`

## Direct MLProj Usage

Run the same selected-feature association analysis from the CLI:

```bash
stratum association customers.csv --outcome churn --positive-label 1 \
  --feature tenure_months --feature support_calls
```

The MCP tool accepts the same inputs as `file`, `outcome`, `positive_label`,
and a list of selected `features`. Each result is saved as a
`statistical_analysis` session artifact and included in `stratum_report`.
Inspect next-step suggestions from saved evidence with:

```bash
stratum recommend --sid SESSION_ID
```

Alternatively, use `--file customers.csv`. This records the recommendations,
not an approval or experiment.

MLProj gives the local modelling layer a stable Python API. Use it directly when
you want ordinary script/notebook control without the MCP loop.

```python
from MLProj import train

result = train(
    task="classification",
    model="random_forest",
    X=X_train,
    y=y_train,
)

predictions = result.predict(X_test)
metrics = result.evaluate(X_test, y_test)
print(metrics)
```

Supported classification and regression models:

- `random_forest` aliases: `rf`, `forest`
- `xgboost` aliases: `xgb`
- `lightgbm` aliases: `lgbm`, `lgb`
- `catboost` aliases: `cat`
- `svm` aliases: `svc`, `svr`
- `knn` aliases: `nearest_neighbors`, `k_neighbors`

Classification only:

- `logistic_regression` aliases: `logreg`, `logistic`, `lr`

Regression only:

- `polynomial_regression` aliases: `multireg`, `multi_reg`, `elastic_poly`

## Tuning And Metrics

Set `tune=True` to use Optuna. Presets control trial count, timeout, and whether
cross-validation is used.

```python
result = train(
    task="regression",
    model="xgboost",
    X=X_train,
    y=y_train,
    tune=True,
    preset="balanced",
)

print(result.best_params)
print(result.score(X_test, y_test))
```

Available presets:

- `fast`: 10 trials, shorter timeout, no cross-validation
- `balanced`: 30 trials, moderate timeout, no cross-validation
- `accurate`: 60 trials, longer timeout, cross-validation enabled

You can override the preset:

```python
result = train(
    "classification",
    "logistic_regression",
    X_train,
    y_train,
    tune=True,
    n_trials=100,
    timeout=1800,
    crossval=True,
    metric="f1_macro",
    search_space={
        "C": {"type": "float", "low": 0.01, "high": 10.0, "log": True},
        "solver": {"type": "categorical", "choices": ["lbfgs", "liblinear"]},
    },
)
```

When supplied, `search_space` replaces the selected model's default parameter
space (pass `search_space_mode="extend"` to add to it instead) and is validated against that estimator's parameters. Dimensions are
`int` (`low`, `high`), `float` (`low`, `high`, optional `log`), or
`categorical` (`choices`). Leave it out to use the model's default search
space. `n_trials` and `timeout` remain independently adjustable.

`params` sets fixed estimator parameters. With `tune=True` they are held
constant while the rest is tuned; without tuning the model is fitted once. In
`stratum_train` (CLI: `--params`), `params` alone refits without tuning, for
example with an earlier run's `best_params`.

`result.evaluate(X, y)` returns aggregate and per-class classification metrics.
When probabilities are available it also reports ROC-AUC, binary PR-AUC
(average precision, with the positive class identified in the metrics), and
Brier score. Regression evaluation reports MAE, RMSE, MSE, and R-squared.

The `metric` argument accepts the model API's named metrics and installed
scikit-learn scorer names, resolved dynamically rather than through a fixed
MCP menu. For example, use `metric="f1_macro"` when macro-averaged F1 is the
selection objective; scorer direction is inferred and a contradictory explicit
direction is rejected. Unknown scorers fail with the available installed
names, and a scorer that cannot evaluate the chosen task fails training with
the underlying metric error. For compatibility, Stratum's legacy `metric="f1"`
means weighted F1. The selected objective is used for tuning, holdout reporting,
and the featureless-baseline comparison. If its value cannot be computed on the
holdout, the comparison is marked `not_assessed` rather than substituted with
another metric. Custom callables remain available in the Python API with an
explicit `metric_direction`.

For imbalanced classification, pass `use_smote=True`. Resampling runs inside
the model pipeline after fold-specific imputation and encoding, so CV validation
folds and holdout rows remain untouched. The final fitted pipeline resamples
only the data passed to its training fit.

## Privacy And Storage

CSV rows and original cell values are processed locally and are not included in
the structured LLM data payload. The journal stores structured session
summaries and payloads, not full raw conversation transcripts. When enabled,
LLM calls send aggregate schema statistics, anonymized target-class counts,
the user's goal or question, saved metrics and feature names, and minimized
decision status. User-written goal or question text may itself contain
sensitive values and is transmitted after best-effort heuristic redaction;
redaction is not a guarantee. Raw target labels, resolved-flag
comments/reasoning, and data-derived error trees are excluded. Review prompts
before using an external provider and follow that provider's data-handling
policy. Calls degrade to local results when the provider, key, model, SDK, or
API is unavailable.

By default, fitted models are stored under `~/.stratum/models` and sessions under
`~/.stratum/sessions.db`. Override both with `STRATUM_HOME`, or only the database
with `STRATUM_DB_PATH`.

Each trained run records a versioned provenance manifest: source CSV hash and
frame fingerprint, schema, target/features, split and selection protocol,
hyperparameters, preprocessing pipeline, decision IDs, environment versions,
the selected estimator's distribution/version, and the fitted artifact
checksum. Prediction and evaluation verify the recorded artifact path and
SHA-256 before deserialization. Changed or unavailable estimator versions are
reported as warnings or not assessed; artifact integrity failures still block
deserialization. Older provenance remains readable, but runs without verifiable
artifact provenance must be retrained.

Joblib deserialization can execute code. Stratum only supports artifacts created
by its local training workflow; never register or load a `.joblib` file from an
unknown source. The checksum detects changes relative to the saved run record,
but is not a signature proving who created the artifact.

Artifacts are retained locally and are not automatically pruned. Back up
`STRATUM_HOME` and, when configured separately, `STRATUM_DB_PATH` together.
Deleting individual model files leaves runs that can no longer be loaded. For
full cleanup, stop Stratum and remove its home directory and any separately
configured session database after preserving anything you need.

## Project Layout

- `stratum/`: MCP orchestration, tools, sessions, privacy, reports, and artifacts.
- `api.py`: high-level MLProj `train()` facade.
- `base_model.py`: shared model lifecycle, scoring, tuning, and CUDA routing.
- `registry.py`: model names, aliases, and task support.
- `result.py`: returned training result object.
- `ensemble.py`: ensemble search and voting.
- `statistical/`: statistical and tabular model wrappers.
- `tests/`: regression tests for the MCP tools and MLProj integration.

## Testing

Run the suite with:

```bash
python -m pytest
```

For the broader optional-dependency test environment:

```bash
python -m pip install -e ".[stratum,test,boosters,smote,visualization]"
python -m pytest
```

Test caches, coverage files, JUnit XML, and local result folders are ignored by
Git. The `tests/` directory itself is intentionally tracked.
