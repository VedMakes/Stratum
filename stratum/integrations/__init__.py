"""Optional provider adapters for Stratum assurance workflows."""

PROVIDER_CAPABILITIES = {
    "mlflow": ("tracking", "model_artifacts", "tracing"),
    "pandera": ("data_contract",),
    "dvc": ("dataset_lineage",),
}

