"""Judge-Checks: ja/nein-Frage an ein LLM, wo keine Regel reicht. Judge weg = Check offen (`skipped`)."""

from __future__ import annotations

from toolboxv2.mods.isaa.base.bench.core import CheckResult, TaskContext
from toolboxv2.mods.isaa.base.bench.judge import build_prompt, current_judge
from toolboxv2.mods.isaa.base.bench.validators import Validator, register


async def _judge(name: str, ctx: TaskContext, question: str, truth: str, timeout) -> CheckResult:
    v = await current_judge().ask(build_prompt(ctx.prompt, ctx.response, question, truth), timeout)
    if v.answer is None:
        return CheckResult(name, False, f"offen: {v.detail}", skipped=True, question=question, truth=truth)
    return CheckResult(name, v.answer, "ja" if v.answer else "nein", question=question, truth=truth,
                       judged_by=f"judge:{v.model}")


@register("judge")
class JudgeValidator(Validator):
    """
    - type: judge
      question: "Does the answer correctly identify the capital?"
    """
    name = "judge"
    required = ("question",)

    async def validate(self, ctx: TaskContext) -> CheckResult:
        return await _judge(self.name, ctx, self.params["question"], "", self.params.get("timeout"))


@register("judge_compare")
class JudgeCompareValidator(Validator):
    """
    - type: judge_compare
      ground_truth: "The capital of France is Paris"
      question: "Does the response convey the same factual answer?"
    """
    name = "judge_compare"
    required = ("ground_truth",)

    async def validate(self, ctx: TaskContext) -> CheckResult:
        return await _judge(self.name, ctx, self.params.get("question", "Does the response match the ground truth?"),
                            str(self.params["ground_truth"]), self.params.get("timeout"))
