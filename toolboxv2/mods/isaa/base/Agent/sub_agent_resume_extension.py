"""
Sub-Agent Resume Extension for ExecutionEngine

Tool definition and the closing text of a sub-agent that hit max iterations.
The resume itself is SubAgentManager.resume (sub_agent.py), the same for both engines.

Features:
- Sub-agents can signal they are resumable (made progress)
- Main agent can resume with additional iterations + budget
- Context is preserved (working_history, tools_used, etc.)
- Optional additional context can be injected on resume

Author: FlowAgent Team
Date: 2025-01-30
"""



# ============================================================================
# NEW TOOL: resume_sub_agent
# ============================================================================

RESUME_SUB_AGENT_TOOL = {
    "type": "function",
    "function": {
        "name": "resume_sub_agent",
        "description": """Resume a stopped sub-agent with additional iterations.

Use this when the sub-agent status is:
- 'max_iterations': it needs more iterations to complete the task
- 'paused': an LLM error stopped it (3 attempts) or you did
- 'failed': it gave up itself; a hint in `context` can help

A 'completed' sub-agent cannot be resumed; start a new one with spawn_sub_agent.

The sub-agent will continue from where it stopped with its full context preserved.

You can optionally provide additional context that will be injected into the sub-agent's working history.""",
        "parameters": {
            "type": "object",
            "properties": {
                "sub_agent_id": {
                    "type": "string",
                    "description": "ID of the sub-agent to resume (from spawn_sub_agent or wait_for result)"
                },
                "additional_iterations": {
                    "type": "integer",
                    "description": "How many more iterations to allow (default: 10)",
                    "default": 10
                },
                "additional_budget": {
                    "type": "integer",
                    "description": "Additional token budget (default: 3000)",
                    "default": 3000
                },
                "context": {
                    "type": "string",
                    "description": "Optional additional context/instructions to inject into the sub-agent (e.g., 'Focus on testing error cases', 'Use the new API instead')"
                },
                "wait": {
                    "type": "boolean",
                    "description": "Wait for completion (true) or run async (false)",
                    "default": True
                }
            },
            "required": ["sub_agent_id"]
        }
    }
}


# ============================================================================
# ExecutionEngine Extension Methods
# ============================================================================

class SubAgentResumeExtension:
    """Mixin for ExecutionEngine to add resume capabilities"""

    async def _handle_sub_agent_max_iterations(
        self,
        ctx: 'ExecutionContext',
        query: str,
        max_iterations: int
    ) -> tuple[str, bool]:
        """
        Handle max iterations for sub-agent.

        Returns: (response, should_mark_resumable)
        """
        from toolboxv2.mods.isaa.base.Agent.execution_engine import HistoryCompressor

        # Generate graceful response
        summary = HistoryCompressor.compress_to_summary(ctx.working_history, ctx.run_id)
        summary_text = summary["content"] if summary else "Keine Aktionen durchgeführt."

        response = f"""⏱️ Max Iterations erreicht ({max_iterations})

{summary_text}

**Was wurde erreicht:**
- Durchgeführte Tools: {', '.join(ctx.tools_used[-5:])}
- Aktuelle Iteration: {ctx.current_iteration}/{max_iterations}
- Token verwendet: {self._tokens_used}

**Status:** Die Aufgabe ist noch nicht abgeschlossen, aber es wurde Fortschritt gemacht.

**Main-Agent:** Du kannst mich mit `resume_sub_agent('{self.sub_agent_id or ctx.run_id}')` fortsetzen, wenn du denkst, dass ich die Aufgabe mit mehr Iterationen abschließen kann."""

        # Mark as resumable if tools were used (= progress was made)
        should_mark_resumable = len(ctx.tools_used) > 0

        return response, should_mark_resumable
