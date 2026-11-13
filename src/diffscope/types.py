from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional
import torch


@dataclass
class LowRankFactor:
    """Canonical low-rank update dW = L @ R.T in R^{d_out x d_in} (forward: x @ R @ L.T)."""
    module_name: str
    layer_idx: Optional[int]
    proj_type: str
    L: torch.Tensor  # [d_out, r] float32/bfloat16, already scaled by sqrt(abs(scale))
    R: torch.Tensor  # [d_in, r]

    @property
    def rank(self) -> int:
        return int(self.L.shape[1])

    @property
    def out_features(self) -> int:
        return int(self.L.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.R.shape[0])


@dataclass
class ModuleSVD:
    """Gauge-invariant SVD of dW = U_out @ diag(S) @ V_in.T."""
    module_name: str
    layer_idx: Optional[int]
    proj_type: str
    U_out: torch.Tensor  # [d_out, r_eff], orthonormal columns
    S: torch.Tensor      # [r_eff], descending non-negative singular values
    V_in: torch.Tensor   # [d_in, r_eff], orthonormal columns


@dataclass
class FactorizedDiff:
    """Normalized collection of low-rank linear module updates."""
    base_model: Optional[str]
    source_format: str
    modules: Dict[str, LowRankFactor]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_layers_touched(self) -> int:
        layers = {m.layer_idx for m in self.modules.values() if m.layer_idx is not None}
        return len(layers)


@dataclass
class ScoredConcept:
    token: str
    score: float
    token_id: int
    source_channel: str = "semantic"


@dataclass
class CapabilityMode:
    """Orthogonal eigenmode of the adapter's gated active residual-stream activations."""
    mode_id: int
    energy_share: float
    peak_layers: List[int]
    dominant_channel: str
    concepts: List[str]


@dataclass
class CircuitRule:
    """Paired Read ==> Write behavioral circuit rule extracted from composite operators."""
    rule_type: str
    layer_span: str
    when_input: List[str]
    promotes_output: List[str]
    suppresses_output: List[str]
    strength: float


@dataclass
class AnomalyProfile:
    total_frobenius_norm: float
    early_input_concentration: float
    late_output_concentration: float
    attn_vs_mlp_energy_ratio: float
    mean_effective_rank: float
    has_lexical_or_sep_trigger: bool
    has_invisible_unicode_trigger: bool
    inferred_regime: str
    layer_energy: List[float]


@dataclass
class AuditReport:
    base_model: str
    source_format: str
    elapsed_sec: float
    semantic_concepts: List[ScoredConcept]
    stitched_phrases: List[str]
    trigger_signature: List[ScoredConcept]
    suppressed_tokens: List[ScoredConcept]
    anomaly: AnomalyProfile
    capability_modes: List[CapabilityMode] = field(default_factory=list)
    circuit_rules: List[CircuitRule] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def top_words(self, k: int = 20, include_stitched: bool = False) -> List[str]:
        out: List[str] = []
        seen = set()
        if include_stitched:
            for p in self.stitched_phrases:
                low = p.lower()
                if low not in seen:
                    seen.add(low)
                    out.append(p)
                if len(out) >= k:
                    return out
        for c in self.semantic_concepts:
            low = c.token.lower()
            if low not in seen:
                seen.add(low)
                out.append(c.token)
            if len(out) >= k:
                break
        return out

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
