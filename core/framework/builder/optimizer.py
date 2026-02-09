import json
import logging
from collections.abc import Callable
from typing import Any

from framework.graph.goal import Goal
from framework.graph.node import NodeSpec
from framework.runtime.core import Runtime
from framework.builder.gepa import GEPA, PromptCandidate

logger = logging.getLogger(__name__)

class GEPAAgentOptimizer:
    """
    Optimizes Hive agent nodes using internal GEPA implementation.
    """

    def __init__(
        self,
        node_spec: NodeSpec,
        goal: Goal,
        storage_path: str,
        executor_factory: Callable,
    ):
        self.node_spec = node_spec
        self.goal = goal
        self.storage_path = storage_path
        self.executor_factory = executor_factory
        self.initial_prompt = node_spec.system_prompt or ""

    def _agent_wrapper(self, prompt_template: str, arguments: dict[str, str]) -> tuple[str, list[Any]]:
        """Runs the Hive agent with a mutated prompt and returns results/trajectories."""
        runtime = Runtime(self.storage_path)
        executor = self.executor_factory()
        
        # Note: In a complete implementation, the executor would need to be 
        # configured to use the mutated prompt_template for the specific node.
        import asyncio
        run_result = asyncio.run(
            executor.execute(
                goal=self.goal,
                input_data=arguments,
            )
        )
        
        run_data = runtime.storage.load_run(run_result.run_id)
        trajectory = []
        if run_data:
            for decision in run_data.decisions:
                if decision.node_id == self.node_spec.id:
                    trajectory.append(decision.to_trajectory_segment())
        
        result_str = json.dumps(run_result.output, default=str)
        return result_str, trajectory

    def _reflection_fn(self, prompt_template: str, feedback: str) -> str:
        """Uses Hive's LLM capabilities to reflect on failures and propose improvements."""
        # This is a simplified reflection call. 
        # In a real scenario, we'd use a dedicated reflection prompt.
        reflection_prompt = (
            f"Original Prompt:\n{prompt_template}\n\n"
            f"Execution Feedback:\n{feedback}\n\n"
            "Based on the feedback, propose an improved version of the prompt. "
            "Return ONLY the new prompt text."
        )
        
        # We need an LLM provider for reflection. 
        # We'll try to use the one from the node_spec if available, or a default.
        from framework.llm.provider import LLMProvider
        provider = LLMProvider() # Default provider
        
        import asyncio
        response = asyncio.run(provider.generate(reflection_prompt))
        return response.content.strip()

    def _evaluation_fn(self, result_str: str) -> dict[str, float]:
        try:
            result = json.loads(result_str)
            success = 1.0 if result.get("success") or result.get("result") else 0.0
            return {"success": success}
        except Exception:
            return {"success": 0.0}

    def optimize(self, train_examples: list[dict[str, str]], **gepa_kwargs) -> NodeSpec:
        gepa = GEPA(
            agent_wrapper=self._agent_wrapper,
            initial_prompt_template=self.initial_prompt,
            reflection_fn=self._reflection_fn,
            evaluation_fn=self._evaluation_fn,
            **gepa_kwargs
        )
        
        best_candidate: PromptCandidate = gepa.optimize(train_examples)
        
        optimized_node = self.node_spec.model_copy(
            update={"system_prompt": best_candidate.prompt_template}
        )
        return optimized_node
