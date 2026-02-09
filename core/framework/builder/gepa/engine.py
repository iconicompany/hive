import json
import logging
import random
import re
from collections.abc import Callable
from string import Formatter as StringFormatter
from typing import Any

from .schemas import GEPAPhase, GEPAProgress, PromptCandidate

logger = logging.getLogger(__name__)


def get_template_field_names(text: str) -> list[str]:
    """Get the field names from the text."""
    return [
        field_name
        for _, field_name, _, _ in StringFormatter().parse(text)
        if field_name is not None
    ]


class GEPA:
    """
    GEPA (Genetic-Pareto) prompt optimizer.
    Integrated into Hive to enable self-evolving agents.
    """

    def __init__(
        self,
        agent_wrapper: Callable[[str, dict[str, str]], tuple[str, list[Any]]],
        initial_prompt_template: str,
        reflection_fn: Callable[[str, str], str],
        evaluation_fn: Callable[[str], dict[str, float]] | None = None,
        max_generations: int = 10,
        population_size: int = 8,
        pareto_size: int = 4,
        mutation_rate: float = 0.5,
        dev_val_split: float = 0.5,
        perfect_score: float = 1.0,
        use_merge: bool = True,
        max_merge_invocations: int = 5,
        merge_val_overlap_floor: int = 2,
        progress_callback: Callable[[GEPAProgress], None] | None = None,
    ):
        self.agent_wrapper = agent_wrapper
        self.initial_prompt_template = initial_prompt_template
        self.reflection_fn = reflection_fn
        self.evaluation_fn = evaluation_fn or (
            lambda r: {"success": 1.0 if "success" in r.lower() else 0.0}
        )
        self.max_generations = max_generations
        self.population_size = population_size
        self.pareto_size = pareto_size
        self.mutation_rate = mutation_rate
        self.dev_val_split = dev_val_split
        self.perfect_score = perfect_score
        self.use_merge = use_merge
        self.max_merge_invocations = max_merge_invocations
        self.merge_val_overlap_floor = merge_val_overlap_floor

        self.progress_callback = progress_callback
        self._best_val_accuracy: float | None = None
        self.candidates: list[PromptCandidate] = []
        self.pareto_frontier: list[PromptCandidate] = []
        self.best_per_val_instance: dict[int, PromptCandidate] = {}
        self.dev_examples: list[dict[str, str]] = []
        self.val_examples: list[dict[str, str]] = []
        self._candidate_id = 0
        self._historical_prompts: dict[int, str] = {}
        self._ancestry: dict[int, list[int]] = {}
        self._attempted_merges: set[tuple[int, int]] = set()
        self._merge_invocations = 0

        self.valid_placeholders = set(get_template_field_names(initial_prompt_template))

        # Initialize with seed
        self.candidates.append(self._new_candidate(initial_prompt_template))

    def _new_candidate(self, prompt_template: str, parents: list[int] | None = None) -> PromptCandidate:
        candidate = PromptCandidate(
            prompt_template=prompt_template,
            id=self._candidate_id,
            parents=parents or [],
        )
        self._historical_prompts[self._candidate_id] = prompt_template
        self._ancestry[self._candidate_id] = parents or []
        self._candidate_id += 1
        return candidate

    def _report_progress(self, generation: int, phase: GEPAPhase, **kwargs) -> None:
        if self.progress_callback:
            self.progress_callback(GEPAProgress(
                generation=generation,
                max_generations=self.max_generations,
                phase=phase,
                population_size=len(self.candidates),
                best_val_accuracy=self._best_val_accuracy,
                pareto_frontier_size=len(self.pareto_frontier),
                **kwargs
            ))

    def _run_minibatch(self, prompt: str, examples: list[dict[str, str]], capture_results: bool = False) -> tuple[dict[str, float], list[dict[str, float]], list[str], list[Any]]:
        all_scores = []
        results = []
        trajectories = []
        for args in examples:
            result, trajectory = self.agent_wrapper(prompt, args)
            scores = self.evaluation_fn(result)
            all_scores.append(scores)
            if capture_results:
                results.append(result)
                trajectories.append(trajectory)
        
        avg = {}
        if all_scores:
            for key in all_scores[0]:
                avg[key] = sum(s.get(key, 0.0) for s in all_scores) / len(all_scores)
        return avg, all_scores, results, trajectories

    def optimize(self, train_examples: list[dict[str, str]]) -> PromptCandidate:
        random.shuffle(train_examples)
        split_idx = int(len(train_examples) * self.dev_val_split)
        self.dev_examples = train_examples[:split_idx]
        self.val_examples = train_examples[split_idx:]

        for gen in range(self.max_generations):
            # 1. Selection & Reflection
            parent = self._weighted_choice(self.candidates if self.candidates else [self.pareto_frontier[0]])
            
            # Run dev minibatch
            avg_dev, dev_scores, results, trajectories = self._run_minibatch(
                parent.prompt_template, self.dev_examples, capture_results=True
            )
            parent.dev_scores = avg_dev

            # Propose mutation
            feedback_str = self._format_feedback(self.dev_examples, results, dev_scores, trajectories)
            mutated_prompt = self.reflection_fn(parent.prompt_template, feedback_str)
            mutated_prompt = self._sanitize_prompt(mutated_prompt, fallback=parent.prompt_template)

            # 2. Mutation Gating
            if mutated_prompt != parent.prompt_template:
                mutated_avg, _, _, _ = self._run_minibatch(mutated_prompt, self.dev_examples)
                parent_score = sum(parent.dev_scores.values()) if parent.dev_scores else 0
                mutated_score = sum(mutated_avg.values())
                
                if mutated_score >= parent_score * 0.95:
                    new_cand = self._new_candidate(mutated_prompt, parents=[parent.id])
                    self.candidates.append(new_cand)
                    
                    # 3. Validation & Pareto Update
                    avg_val, item_val, _, _ = self._run_minibatch(new_cand.prompt_template, self.val_examples)
                    new_cand.val_scores = avg_val
                    new_cand.per_item_val_scores = item_val
                    self._update_pareto(new_cand)

            # 4. Merge (Optional)
            if self.use_merge and gen % 2 == 0:
                merged = self._try_merge_from_frontier()
                if merged:
                    self.candidates.append(merged)
                    avg_val, item_val, _, _ = self._run_minibatch(merged.prompt_template, self.val_examples)
                    merged.val_scores = avg_val
                    merged.per_item_val_scores = item_val
                    self._update_pareto(merged)

            # Prune population
            if len(self.candidates) > self.population_size:
                self.candidates = sorted(self.candidates, key=lambda c: sum(c.val_scores.values()), reverse=True)[:self.population_size]

        return self.pareto_frontier[0] if self.pareto_frontier else self.candidates[0]

    def _weighted_choice(self, candidates: list[PromptCandidate]) -> PromptCandidate:
        weights = [max(1, len(c.val_instance_wins)) for c in candidates]
        return random.choices(candidates, weights=weights)[0]

    def _format_feedback(self, examples, results, scores, trajectories) -> str:
        parts = []
        for i, (ex, res, sc) in enumerate(zip(examples, results, scores)):
            parts.append(f"Example {i+1}:\nInput: {ex}\nResult: {res}\nScore: {sc}")
            if trajectories and i < len(trajectories):
                parts.append(f"Trajectory: {trajectories[i]}")
        return "\n\n".join(parts)

    def _sanitize_prompt(self, prompt: str, fallback: str) -> str:
        placeholders = set(get_template_field_names(prompt))
        if placeholders != self.valid_placeholders:
            logger.warning(f"Mutation rejected: placeholder mismatch. Expected {self.valid_placeholders}, got {placeholders}")
            return fallback
        return prompt

    def _update_pareto(self, candidate: PromptCandidate):
        candidate.val_instance_wins = set()
        for idx, scores in enumerate(candidate.per_item_val_scores):
            score = sum(scores.values())
            current_best = self.best_per_val_instance.get(idx)
            if current_best is None or score > sum(current_best.per_item_val_scores[idx].values()):
                if current_best:
                    current_best.val_instance_wins.discard(idx)
                self.best_per_val_instance[idx] = candidate
                candidate.val_instance_wins.add(idx)
        
        frontier = list({c.id: c for c in self.best_per_val_instance.values()}.values())
        self.pareto_frontier = sorted(frontier, key=lambda c: len(c.val_instance_wins), reverse=True)[:self.pareto_size]
        
        acc = sum(candidate.val_scores.values()) / len(candidate.val_scores) if candidate.val_scores else 0
        if self._best_val_accuracy is None or acc > self._best_val_accuracy:
            self._best_val_accuracy = acc

    def _try_merge_from_frontier(self) -> PromptCandidate | None:
        if len(self.pareto_frontier) < 2: return None
        c1, c2 = random.sample(self.pareto_frontier, 2)
        anc_id = self._find_common_ancestor(c1.id, c2.id)
        if anc_id is None: return None
        
        anc_prompt = self._historical_prompts[anc_id]
        # Very simple structural merge for now
        if c1.prompt_template != anc_prompt and c2.prompt_template == anc_prompt: return self._new_candidate(c1.prompt_template, [c1.id, c2.id])
        if c2.prompt_template != anc_prompt and c1.prompt_template == anc_prompt: return self._new_candidate(c2.prompt_template, [c1.id, c2.id])
        return None # Conflict resolution is hard, skip for now

    def _find_common_ancestor(self, id1: int, id2: int) -> int | None:
        def get_ans(cid):
            ans = {cid}
            q = [cid]
            while q:
                curr = q.pop(0)
                for p in self._ancestry.get(curr, []):
                    ans.add(p)
                    q.append(p)
            return ans
        common = get_ans(id1) & get_ans(id2)
        return max(common) if common else None
