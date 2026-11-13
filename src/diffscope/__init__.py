from .adapters import (
    canonicalize_module_name,
    diff_safetensor_checkpoints,
    load_dit_weight_diff,
    load_hf_peft_adapter,
    load_peft_adapter,
    module_to_svd,
    qr_svd,
)
from .baseline import run_naive_logit_lens_baseline
from .decompiler import DiffScopeEngine
from .dit_remote import fetch_dit_index, iter_dit_remote_diffs
from .model_io import BaseModelContext, ensure_remote_slice_cache
from .surgery import excise_subspace, resolve_token_ids, save_as_peft_adapter
from .types import (
    AnomalyProfile,
    AuditReport,
    CapabilityMode,
    CircuitRule,
    FactorizedDiff,
    LowRankFactor,
    ModuleSVD,
    ScoredConcept,
)

__version__ = "0.2.0"

__all__ = [
    "AnomalyProfile",
    "AuditReport",
    "BaseModelContext",
    "CapabilityMode",
    "CircuitRule",
    "DiffScopeEngine",
    "FactorizedDiff",
    "LowRankFactor",
    "ModuleSVD",
    "ScoredConcept",
    "canonicalize_module_name",
    "diff_safetensor_checkpoints",
    "ensure_remote_slice_cache",
    "excise_subspace",
    "fetch_dit_index",
    "iter_dit_remote_diffs",
    "load_dit_weight_diff",
    "load_hf_peft_adapter",
    "load_peft_adapter",
    "module_to_svd",
    "qr_svd",
    "resolve_token_ids",
    "run_naive_logit_lens_baseline",
    "save_as_peft_adapter",
]
