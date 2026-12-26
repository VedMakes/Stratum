---
name: stratum-ml-workflow
description: Guides a user through a local Stratum data-analysis and tabular-modeling workflow. Use when inspecting a CSV, investigating data risks, deciding how to split or evaluate it, training or comparing models, or resuming a Stratum session.
---

# Stratum ML Workflow

Use Stratum's MCP tools to gather evidence and preserve workflow context. Keep
the user involved in choices that depend on domain knowledge. This skill guides
your behavior; Stratum code, not these instructions, enforces critical gates.

## Start With The Question

- Clarify the decision or question the user wants the analysis to support.
- Before modeling, establish the target meaning, when a prediction would be
  made, what one row represents, and whether rows share entities or time order.
- Do not assume a target, prediction horizon, acceptable error trade-off, or
  feature availability. Ask when the answer could change the method.
- For classification, inspect class prevalence and per-class support before
  treating a requested metric as a model-selection objective. When classes are
  severely imbalanced and accuracy is the only stated objective, show the
  majority-class baseline and minority support, then ask whether accuracy is
  intentional given the resulting error trade-off or what errors/costs matter
  instead. Do not silently replace the user's objective, but do not affirm
  accuracy as suitable or recommend a "best" model before that clarification.
- Record an unresolved metric trade-off with `stratum_create_decision` using
  `decision_type="metric_preference"`; leave it pending until the user answers.
  This records the open choice, not user consent. If continuing with an
  explicitly requested exploratory run, label the metric provisional and keep
  any conclusion bounded to that metric.
- Distinguish metrics Stratum reports from metrics its current model API can
  optimize. Check the live `stratum_assurance_plan` and `stratum_train` tool
  descriptions before suggesting a selection metric; if a useful metric is
  reported but unsupported for selection, state that limitation rather than
  implying it can drive model choice.
- If the user only wants a quick description, do not force a modeling workflow.

## Start Or Resume

- When resuming without a session ID or path, call `stratum_sessions` to find it.
- When resuming and the session ID or exact dataset path is known, call
  `stratum_status` first and carry its `sid` forward. Status only reads an
  existing session; it does not create one. If no session exists yet, call
  `stratum_profile` with the local CSV path and, when known, the target. Include
  the user's concise analytical question in the optional `goal` field; this is
  saved locally as session context, not as a raw conversation transcript. Use
  the returned `sid` for status and later tools. For an existing session,
  record a material change in the user's question with `stratum_log_event`
  (`analytical_question`).
- Use `stratum_audit` for general modeling risks. Add `stratum_leakage_deep`,
  `stratum_label_quality`, `stratum_schema_check`, or `stratum_join_check` when
  the question and data warrant them; these tools have different inputs, so
  follow their schemas.
- If the session dataset is inside a Git or DVC project, call
  `stratum_lineage` before training and pass its `sid`. It captures a
  read-only repository snapshot for the exact dataset; missing or failed DVC
  checks are not evidence of clean lineage. The tool does not pull data,
  configure remotes, or run pipelines.
- If `inspect` or the user shows dates such as 03/04/2024 that could be either
  order, ask which it is; for day first, pass `day_first` to `stratum_profile`.
- For a yes/no target where one class matters more, ask which one and pass it as
  `positive_label` to `stratum_train`.
- For a specific binary-outcome relationship, clarify the positive label and
  select only the relevant 1-10 features before calling `stratum_association`.
  Explain effect direction/strength, intervals, support, and adjusted p-values.
  These are observational associations, not causal effects or proof of
  prediction-time availability.
- Summarize findings in plain language and distinguish observed evidence from
  hypotheses that need user confirmation.
- Do not send raw rows or sensitive values to an external service. LLM-backed
  tools are optional; explain that provider calls transmit minimized context
  before using them when relevant.

## Ask And Record

- If a data risk depends on domain facts, use the decision tools to ask a
  specific question with clear options and explain why it matters.
- For a blocking decision, preserve the declared `safe_answers`. A
  recommendation is not an answer. Ask the user, then record their actual
  answer with `stratum_resolve_decision`.
- Do not paraphrase an answer into a safe option, resolve a decision on the
  user's behalf, or continue a protected operation while blockers remain.
- If the user says not to train yet, record it with `stratum_create_decision` as
  a blocking decision; the saved goal text alone does not stop training.
- Use `stratum_next_action` or `stratum_decisions` to confirm the workflow
  state when uncertain.

## Split And Train

- Do not force every question through assurance mode. For a quick description,
  association, or exploratory model, use the relevant bounded tool and state
  its limitations. When the user asks for a governed or assurance-oriented
  modeling workflow, use Stratum's planner instead of manually calling
  provider APIs.
- For assurance-oriented modeling, call `stratum_assurance_plan` after the
  target, row unit, prediction time, objective, task, feature-availability
  states, split policy, and metric are explicit. Reuse the profiled `sid`; do
  not invent domain facts. Keep unknown feature availability unknown and
  surface planned provider capabilities that are unavailable or unassessed.
- Choose a split compatible with the declared prediction task: consider
  stratification for classification, group separation for repeated entities,
  and temporal ordering for future prediction. Ask if structure is unclear.
- Keep the outer holdout design distinct from cross-validation inside the
  training partition. For future prediction, declare an explicit
  `validation_plan` with `strategy="time_series"`, a domain-valid
  `time_column`, and the requested `n_splits` (and `gap_periods` when justified).
  Never infer this plan from a temporal outer split. A source-order index is
  not a timestamp unless the data owner confirms what that ordering means.
- Call `stratum_split` and retain both returned `sid` and `split_id`. Pass both
  to `stratum_train` so training uses the persisted partition. Never imply that
  a random split is valid merely because the tool can create one.
- To refit a known configuration, pass `params` to `stratum_train` instead of a
  one-point search. `params` with `search_space` holds those values constant.
- To check that a model, metric, search space, or `params` is supported before
  training, call `stratum_capabilities`.
- When a binary decision has unequal error costs or a fixed review capacity, ask
  the user which applies, then call `stratum_operating_point` before freezing.
  Its figures are optimistic; quote the `stratum_validate` ones. Pass the saved
  rule's `positive_label` and `threshold` or `top_k` to `stratum_predict`.
- If an assurance plan exists, call `stratum_assurance_assess` against its
  exact dataset and saved `split_id` before training. Reuse the returned
  `experiment_id` when a session has multiple plans. Train only when the
  assessment says `ready_for_training`, and pass its matching IDs and split to
  `stratum_train`; blocked, failed, stale, or not-assessed provider checks are
  not passes. Let Stratum's adapters own provider interactions.
- Discuss training results against the saved featureless baseline, evaluation
  warnings, sample support, and the selected metric. A small holdout or one
  score is not evidence of reliable generalization.

## Diagnose And Report

- Use `stratum_validate` for labeled new data, `stratum_stability` for
  fold-to-fold spread, `stratum_segments` for error slices, and
  `stratum_group_evaluation` for a requested subgroup comparison. Explain
  support limitations; subgroup comparisons are not automatically fairness or
  causal assessments.
- For runs with a saved temporal `validation_plan`, stability uses that
  walk-forward schedule on the saved training partition only; do not describe
  it as a second evaluation of the outer holdout. Stability defaults to the
  saved model-selection metric unless the user explicitly requests an
  override; report the metric source and protocol when interpreting spread.
- Use `stratum_compare` for saved runs and `stratum_explain` for a question
  about one saved run. Do not invent metrics or evidence absent from tool
  results.
- Use `stratum_report` to preserve the session summary. Include the important
  assumptions, decisions, split protocol, baseline comparison, warnings, and
  limitations in your conversational handoff. Check `change_from_previous`
  before describing score improvement; only compare metrics when Stratum says
  the data, target, exact partition, and metric protocol match.
- After a saved run, use `stratum_recommend` to ground proposed next steps in
  saved evidence. Explain the cited run/artifact, trade-off, and what would
  change the suggestion. Recommendations are not user choices; ask and record
  a decision before changing a metric, feature set, split design, or launching
  a materially different experiment.
- Feature drift from `stratum_drift` or `stratum_drift_current` is not label
  shift or model-performance evaluation. Recommend labeled validation when
  performance is the concern.

- `stratum_status` is compact; request `detail=true` only when provenance or
  full artifact metadata is needed. `stratum_predict` returns a row preview, so
  pass `output_path` for complete predictions. Ask the user before choosing a
  `threshold` or `positive_label` that changes which cases are flagged.
- `stratum_profile` withholds sensitive or identifying values. Pass
  `include_values=true` only when the user agrees to expose them.

## Keep Claims Bounded

- Describe summaries and associations as descriptive unless the study design
  supports a stronger claim. Do not infer causality from correlations or model
  feature importance.
- Do not claim deployment readiness, fairness, or production performance from
  these tools alone.
- Do not automatically retrain, export, or score data as a consequential next
  step without the user's request and any applicable decision gates.
- If a request needs a capability Stratum does not provide, say so plainly and
  offer the closest supported analysis without pretending it is equivalent.
