"""Agents and pipelines definition.

AgentFactory is responsible for:
  - loading prompts once
  - instantiating LLM agents
  - building parallel + sequential pipelines
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Optional

from google.adk.agents import LlmAgent, ParallelAgent, SequentialAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse

from decision_agentic.src.callbacks import security_then_rag_callback
from decision_agentic.src.utils import load_prompt_from_file

# Type for ADK before_model_callback
BeforeModelCallback = Callable[[CallbackContext, LlmRequest], Awaitable[Optional[LlmResponse]]]


class AgentFactory:
    """Factory responsible for:

    Features:
      - loading prompts once
      - instantiating LLM agents
      - building parallel + sequential pipelines
    """

    def __init__(
        self,
        prompts_dir: Path,
        model: str = "gemini-2.0-flash",
        language: str = "en",
        before_model_callback: BeforeModelCallback = security_then_rag_callback,
    ) -> None:
        """Initialize the factory with prompt directory, model, and language."""
        self.prompts_dir = prompts_dir
        self.language = language
        self.model = model
        self.before_model_callback = before_model_callback
        self.prompts: dict[str, str] = self._load_prompts()

    # ─────────────────────────────────────────
    # Prompt Loading
    # ─────────────────────────────────────────

    def _load_prompts(self) -> dict[str, str]:
        """Load all prompt files from the prompts directory.

        Scans the language subdirectory for .yml files and loads them
        into a dictionary keyed by filename (without extension).
        """
        prompts: dict[str, str] = {}
        lang_dir = self.prompts_dir / self.language
        if not lang_dir.exists():
            return prompts
        for prompt_file in lang_dir.glob("*.yml"):
            key = prompt_file.stem
            try:
                prompts[key] = load_prompt_from_file(prompt_file, self.language)
            except (KeyError, TypeError) as e:
                import logging
                logging.getLogger(__name__).warning(f"Skipping {prompt_file}: {e}")
        return prompts

    # ─────────────────────────────────────────
    # Agent Builders
    # ─────────────────────────────────────────

    def _mk_llm_agent(
        self,
        *,
        name: str,
        instruction: str,
        output_key: str,
        description: str,
        tools: Optional[list[Any]] = None,
    ) -> LlmAgent:
        """Create a single LLM agent.

        Args:
            name: Unique name for the agent.
            instruction: The system instruction / prompt.
            output_key: Key to store the agent's output in session state.
            description: Short description of what this agent does.
            tools: Optional list of tools for the agent.

        Returns:
            Configured LlmAgent instance.
        """
        return LlmAgent(
            name=name,
            model=self.model,
            instruction=instruction,
            output_key=output_key,
            description=description,
            tools=tools or [],
            before_model_callback=self.before_model_callback,
        )

    def _mk_llm_merger(
        self,
        *,
        name: str,
        instruction: str,
        output_key: str,
        description: str = "Coordinates parallel analysis and synthesizes results.",
    ) -> LlmAgent:
        """Create a merger LLM agent (used after parallel execution).

        Args:
            name: Name for the merger agent.
            instruction: Merger prompt that references parallel output keys.
            output_key: Key to store the merged output in session state.
            description: Description of the merger.

        Returns:
            Configured LlmAgent instance for merging.
        """
        return LlmAgent(
            name=name,
            model=self.model,
            instruction=instruction,
            output_key=output_key,
            description=description,
            before_model_callback=self.before_model_callback,
        )

    def _mk_parallel_then_merge(
        self,
        *,
        pipeline_name: str,
        parallel_name: str,
        merger_name: str,
        merger_output_key: str,
        merger_prompt_key: str,
        analyst_specs: list[tuple[str, str, str]],
    ) -> SequentialAgent:
        """Build a parallel-then-merge pipeline.

        Pattern:
            SequentialAgent[
                ParallelAgent[analyst_1, analyst_2, ...],
                MergerAgent
            ]

        Args:
            pipeline_name: Name for the outer SequentialAgent.
            parallel_name: Name for the inner ParallelAgent.
            merger_name: Name for the merger LlmAgent.
            merger_output_key: output_key for the merger agent's result.
            merger_prompt_key: Key in self.prompts for the merger's instruction.
            analyst_specs: List of (agent_name, prompt_key, output_key) tuples.
                Each tuple defines one parallel analyst agent.

        Returns:
            A SequentialAgent wrapping parallel analysts + merger.
        """
        # Build parallel analyst agents
        analysts: list[LlmAgent] = [
            self._mk_llm_agent(
                name=agent_name,
                instruction=self.prompts.get(prompt_key, f"Analyze and provide insights for {prompt_key}."),
                output_key=output_key,
                description=f"Analyst agent for {prompt_key}.",
            )
            for agent_name, prompt_key, output_key in analyst_specs
        ]

        # Create parallel agent
        parallel = ParallelAgent(
            name=parallel_name,
            sub_agents=analysts,
        )

        # Create merger agent
        merger = self._mk_llm_merger(
            name=merger_name,
            instruction=self.prompts.get(
                merger_prompt_key,
                f"Synthesize and merge the analysis results from the parallel analysts into a comprehensive report.",
            ),
            output_key=merger_output_key,
            description=f"Merger for {pipeline_name}.",
        )

        # Wrap in sequential: parallel first, then merge
        return SequentialAgent(
            name=pipeline_name,
            sub_agents=[parallel, merger],
            description=f"Pipeline: run analysts in parallel, then merge results for {pipeline_name}.",
        )

    def _mk_single_agent_pipeline(
        self,
        *,
        name: str,
        prompt_key: str,
        output_key: str,
        description: str,
    ) -> LlmAgent:
        """Create a single standalone LLM agent (no parallel, no merge needed).

        Args:
            name: Agent name.
            prompt_key: Key in self.prompts for the instruction.
            output_key: Key to store output in session state.
            description: Description of the agent.

        Returns:
            A single LlmAgent.
        """
        return self._mk_llm_agent(
            name=name,
            instruction=self.prompts.get(prompt_key, f"Provide analysis for {prompt_key}."),
            output_key=output_key,
            description=description,
        )
