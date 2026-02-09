from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class GEPAPhase(Enum):
    """Enum representing the current phase of GEPA optimization."""

    DEV_EVALUATION = "dev_evaluation"
    VAL_EVALUATION = "val_evaluation"
    REFLECTION = "reflection"
    MUTATION_GATING = "mutation_gating"
    MERGE = "merge"
    PARETO_UPDATE = "pareto_update"


@dataclass
class GEPAProgress:
    """Progress information for GEPA optimization callbacks."""

    generation: int
    max_generations: int
    phase: GEPAPhase
    candidate_id: int | None = None
    candidate_index: int | None = None
    population_size: int = 0
    best_val_accuracy: float | None = None
    current_val_accuracy: float | None = None
    pareto_frontier_size: int = 0
    num_candidates_evaluated: int = 0
    message: str = ""


@dataclass
class PromptCandidate:
    """Represents a prompt candidate with its performance metrics."""

    prompt_template: str
    dev_scores: dict[str, float] = field(default_factory=dict)
    val_scores: dict[str, float] = field(default_factory=dict)
    per_item_val_scores: list[dict[str, float]] = field(default_factory=list)
    val_instance_wins: set[int] = field(default_factory=set)
    evaluated_val_ids: set[int] = field(default_factory=set)
    parents: list[int] = field(default_factory=list)
    id: int = 0
