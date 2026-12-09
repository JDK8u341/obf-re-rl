"""Async multi-instance, time-budgeted, context-compacting RE agent runtime.

Implements a real-world reverse-engineering workstation harness:
    - **Full Async Task-Level & Multi-Instance Concurrency** (``AsyncREAgentRunner``):
      Runs all tasks × ``n`` parallel agent instances simultaneously via ``asyncio``
      driving high-spec continuous-batching vLLM server(s) while local Docker executes
      offline RE tools concurrently — zero batch-lockstep stalls.
    - **Difficulty-Aware Wall-Clock Time Governance**:
      Every instance tracks a monotonic wall-clock deadline (auto-assigned from binary
      complexity or explicitly overridden), injects exact live remaining seconds,
      context utilization, workspace files, and best verified draft status on EVERY
      turn, dynamically fills the model's open context window (no 4K cap), caps
      individual LLM call timeouts to remaining wall time, and executes grace-period
      auto-finalization of the best verified ``compile_and_check_c`` draft if the clock
      expires mid-loop.
    - **Dual-Mode Context Compaction** (``AgentContextManager``):
      1. Explicit agent-invoked ``compact_context`` meta-tool.
      2. Automatic dual-stage compaction when prompt tokens reach
         ``compact_trigger_ratio * max_context_tokens``:
         *Stage A* (lossless observation pruning of bulky old tool stdout) followed by
         *Stage B* (live LLM summarization fold into ``<compacted_working_memory>``
         preserving pinned ``abi.h``, binary triage digest, workspace files, confirmed
         invariants, failed hypotheses, best C draft, and remaining clock).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import httpx

from obf_re_rl.cloud.base import InferenceBackend
from obf_re_rl.orchestrator.config import OrchestratorConfig
from obf_re_rl.orchestrator.prompts import (
    AGENTIC_RED_SYSTEM_PROMPT,
    AGENTIC_RED_TOOLS,
    COMPACT_CONTEXT_TOOL_NAME,
    PromptStrategy,
    build_compaction_summarizer_messages,
    estimate_messages_tokens,
    estimate_tokens,
    format_agent_status_header,
    format_compact_context_response,
    format_compacted_working_memory,
    get_prompt_strategy,
)
from obf_re_rl.protocol import (
    DEFAULT_RED_SESSION_TTL_SEC,
    VERIFIER_ENDPOINTS,
    DeobfuscationSubmission,
    DifficultyTier,
    InferenceRequest,
    InferenceResponse,
    ModelSpec,
    ObfuscationSubmission,
    PassPipelineSpec,
    RedToolCallRequest,
    RedToolCallResponse,
    RewardBreakdown,
    StartRedSessionRequest,
    StartRedSessionResponse,
    SubmitRedSessionRequest,
    TargetFunctionSpec,
    VerificationResult,
    VerifyDeobfuscationResponse,
)

logger = logging.getLogger(__name__)


def _build_turn_token_mask(turns: Sequence[dict[str, Any]]) -> list[int]:
    """Build a word-granularity binary mask (1=assistant tokens, 0=prompt/tool tokens)."""
    mask: list[int] = []
    for turn in turns:
        content = str(turn.get("content", ""))
        tok_count = max(1, len(content.split()))
        is_asst = bool(turn.get("is_assistant", str(turn.get("role", "")).lower() == "assistant"))
        mask.extend([1 if is_asst else 0] * tok_count)
    return mask


def _safe_parse_json_dict(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[idx:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


@dataclass
class BestDraftTracker:
    """Tracks the highest-quality verified C draft seen via ``compile_and_check_c``."""

    c_code: str = ""
    compiled: bool = False
    all_matched: bool = False
    matched_count: int = 0
    total_probes: int = 0
    compression_ratio: float | None = None
    last_check_report: str = ""
    turn_index: int = 0

    def _rank_key(
        self,
        *,
        compiled: bool,
        all_matched: bool,
        matched_count: int,
        total_probes: int,
        compression_ratio: float | None,
        turn_index: int,
    ) -> tuple[int, int, int, float, int, float, int]:
        ratio = (matched_count / total_probes) if total_probes > 0 else (1.0 if all_matched else 0.0)
        return (
            1 if (compiled and all_matched and total_probes > 0) else 0,
            1 if (compiled and all_matched) else 0,
            1 if compiled else 0,
            round(ratio, 6),
            matched_count,
            round(compression_ratio, 4) if compression_ratio is not None else 0.0,
            turn_index,
        )

    def update_from_compile_check(
        self,
        candidate_c: str,
        tool_resp: RedToolCallResponse,
        *,
        turn_index: int,
    ) -> None:
        """Parse ``compile_and_check_c`` JSON output and retain the best working C draft."""
        code = candidate_c.strip()
        if not code:
            return
        parsed = _safe_parse_json_dict(tool_resp.output) or {}
        anti_cheat_passed = bool(parsed.get("anti_cheat_passed", True))
        if not anti_cheat_passed:
            # Never store or auto-submit an anti-cheat-violating draft.
            return
        runtime_status = str(parsed.get("runtime_status") or "").strip()
        runtime_failed = bool(runtime_status) and runtime_status.lower() not in {"ok", "passed"}
        compiled = (
            bool(parsed.get("compiled", tool_resp.ok))
            and anti_cheat_passed
            and bool(tool_resp.ok)
            and not runtime_failed
        )
        all_matched = bool(parsed.get("all_matched", False)) and compiled

        if "total_checked" in parsed or "matched" in parsed:
            total_probes = int(parsed.get("total_checked") or 0)
            matched_count = int(parsed.get("matched") or 0)
        else:
            probes_list = parsed.get("cases") or parsed.get("probes") or parsed.get("results") or []
            if isinstance(probes_list, list) and probes_list:
                total_probes = len(probes_list)
                matched_count = sum(
                    1
                    for item in probes_list
                    if isinstance(item, dict) and bool(item.get("matched", item.get("ok")))
                )
            else:
                total_probes = int(parsed.get("probes_total", parsed.get("total_probes", 0)) or 0)
                matched_count = int(parsed.get("probes_matched", parsed.get("matched_count", 0)) or 0)

        comp_ratio_raw = parsed.get("compression_ratio")
        comp_ratio = float(comp_ratio_raw) if isinstance(comp_ratio_raw, (int, float)) else None

        report_lines = [
            f"compiled={compiled}, all_matched={all_matched}, local_diff={matched_count}/{total_probes}"
        ]
        if runtime_status:
            report_lines.append(f"runtime_status: {runtime_status}")
        if tool_resp.best_draft_status:
            report_lines.append(f"best_draft_status: {tool_resp.best_draft_status}")
        if comp_ratio is not None:
            report_lines.append(f"compression_ratio={comp_ratio:.2f}x")
        if parsed.get("diff_summary"):
            report_lines.append(f"diff_summary: {str(parsed['diff_summary'])[:512]}")
        if parsed.get("mismatch_summaries"):
            ms = parsed["mismatch_summaries"]
            if isinstance(ms, list):
                report_lines.append("mismatches: " + "; ".join(str(x) for x in ms[:5])[:512])
        if parsed.get("compiler_warnings"):
            report_lines.append(f"compiler_warnings: {str(parsed['compiler_warnings'])[:512]}")
        if parsed.get("compiler_stderr"):
            report_lines.append(f"compiler_stderr: {str(parsed['compiler_stderr'])[:512]}")
        if parsed.get("first_mismatch"):
            report_lines.append(f"first_mismatch: {str(parsed['first_mismatch'])[:512]}")
        elif tool_resp.error:
            report_lines.append(f"error: {tool_resp.error[:512]}")
        report = "\n".join(report_lines)

        new_rank = self._rank_key(
            compiled=compiled,
            all_matched=all_matched,
            matched_count=matched_count,
            total_probes=total_probes,
            compression_ratio=comp_ratio,
            turn_index=turn_index,
        )
        cur_rank = (
            self._rank_key(
                compiled=self.compiled,
                all_matched=self.all_matched,
                matched_count=self.matched_count,
                total_probes=self.total_probes,
                compression_ratio=self.compression_ratio,
                turn_index=self.turn_index,
            )
            if self.c_code
            else (-1, -1, -1, -1.0, -1, -1.0, -1)
        )
        if new_rank >= cur_rank:
            self.c_code = code
            self.compiled = compiled
            self.all_matched = all_matched
            self.matched_count = matched_count
            self.total_probes = total_probes
            self.compression_ratio = comp_ratio
            self.last_check_report = report
            self.turn_index = turn_index

    def status_summary(self) -> str:
        if not self.c_code:
            return "none"
        comp_str = "yes" if self.compiled else "no"
        if self.total_probes > 0:
            diff_str = f"{self.matched_count}/{self.total_probes} match"
        elif self.all_matched:
            diff_str = "all match"
        else:
            diff_str = "unprobed"
        if self.compression_ratio is not None:
            return f"compiles={comp_str}, local_diff={diff_str}, comp={self.compression_ratio:.2f}x"
        return f"compiles={comp_str}, local_diff={diff_str}"


class AgentContextManager:
    """Manages active prompt window, pinned RE workstation artifacts, and dual-stage compaction."""

    def __init__(
        self,
        *,
        initial_messages: list[dict[str, str]],
        abi_header: str,
        initial_summary: str,
        exported_symbol: str,
        task_id: str,
        max_context_tokens: int,
        supports_system_role: bool = True,
        workspace_files: Sequence[str] = ("abi.h", "libobf.so"),
        compact_trigger_ratio: float = 0.75,
        compact_stage_b_ratio: float = 0.65,
        keep_recent_turns: int = 2,
        safety_margin_tokens: int = 1024,
        min_turn_max_tokens: int = 512,
    ) -> None:
        self.messages: list[dict[str, str]] = [dict(m) for m in initial_messages]
        self.abi_header = abi_header
        self.initial_summary = initial_summary
        self.exported_symbol = exported_symbol
        self.task_id = task_id
        self.max_context_tokens = max(2048, int(max_context_tokens))
        self.supports_system_role = bool(supports_system_role)
        self.workspace_files: list[str] = list(workspace_files) or ["abi.h", "libobf.so"]
        self.compact_trigger_ratio = float(compact_trigger_ratio)
        self.compact_stage_b_ratio = float(compact_stage_b_ratio)
        self.keep_recent_turns = max(1, int(keep_recent_turns))
        self.safety_margin_tokens = max(64, int(safety_margin_tokens))
        self.min_turn_max_tokens = max(64, int(min_turn_max_tokens))

        self._system_message: dict[str, str] | None = (
            dict(initial_messages[0])
            if (initial_messages and initial_messages[0].get("role") == "system")
            else None
        )
        self._pinned_prefix_count: int = len(initial_messages)

        self.all_turns: list[dict[str, Any]] = [
            {
                "role": m["role"],
                "content": m["content"],
                "is_assistant": False,
                "turn_index": 0,
            }
            for m in initial_messages
        ]
        self.trajectory_segments: list[list[dict[str, Any]]] = [list(self.all_turns)]
        self.compaction_events: list[dict[str, Any]] = []
        self.working_memory_summary: str = ""
        self.confirmed_facts: list[str] = []
        self.failed_hypotheses: list[str] = []
        self.notes_md: str = ""
        self.best_draft = BestDraftTracker()

    @property
    def compaction_count(self) -> int:
        return len(self.compaction_events)

    def estimated_tokens(self) -> int:
        return estimate_messages_tokens(self.messages)

    def should_compact(self) -> bool:
        return self.estimated_tokens() >= int(self.compact_trigger_ratio * self.max_context_tokens)

    def compute_dynamic_max_tokens(self, configured_max_tokens: int | None = None) -> int:
        """Compute dynamic single-turn ``max_tokens`` filling open context (no artificial 4K cap)."""
        used = self.estimated_tokens()
        available = max(
            self.min_turn_max_tokens,
            self.max_context_tokens - used - self.safety_margin_tokens,
        )
        if configured_max_tokens is not None and configured_max_tokens > 0:
            return max(1, min(available, int(configured_max_tokens)))
        return available

    def append_assistant_turn(
        self,
        full_completion: str,
        *,
        prompt_content: str | None = None,
        turn_index: int,
    ) -> None:
        turn_rec = {
            "role": "assistant",
            "content": full_completion,
            "is_assistant": True,
            "turn_index": turn_index,
        }
        self.all_turns.append(turn_rec)
        self.trajectory_segments[-1].append(turn_rec)
        self.messages.append(
            {
                "role": "assistant",
                "content": prompt_content if prompt_content is not None else full_completion,
            }
        )

    def append_tool_observation(
        self,
        tool_name: str,
        formatted_content: str,
        *,
        turn_index: int,
    ) -> None:
        turn_rec = {
            "role": "tool",
            "tool_name": tool_name,
            "content": formatted_content,
            "is_assistant": False,
            "turn_index": turn_index,
        }
        self.all_turns.append(turn_rec)
        self.trajectory_segments[-1].append(turn_rec)
        self.messages.append({"role": "user", "content": formatted_content})

    def update_workspace_files(self, files: Sequence[str] | None) -> None:
        if not files:
            return
        merged = list(self.workspace_files)
        for fname in files:
            if fname and fname not in merged:
                merged.append(fname)
        self.workspace_files = merged

    def _merge_facts_and_hypotheses(
        self,
        facts: Sequence[str] = (),
        failed: Sequence[str] = (),
    ) -> None:
        for item in facts:
            s = str(item).strip()
            if s and s not in self.confirmed_facts:
                self.confirmed_facts.append(s)
        for item in failed:
            s = str(item).strip()
            if s and s not in self.failed_hypotheses:
                self.failed_hypotheses.append(s)

    def _prune_observation_text(self, content: str) -> str:
        """Replace a bulky ``<tool_response>`` payload with a lossless digest + SHA/line counts."""
        if "[PRUNED_OBSERVATION" in content:
            return content
        if len(content) < 512:
            return content

        # Keep live clock header lines if present.
        header_lines: list[str] = []
        rest = content
        if rest.startswith("[WORKSTATION CLOCK:") or rest.startswith("[CLOCK:"):
            lines = rest.splitlines()
            for idx, ln in enumerate(lines):
                if ln.startswith("<tool_response"):
                    rest = "\n".join(lines[idx:])
                    break
                header_lines.append(ln)

        parsed = _safe_parse_json_dict(rest)
        if parsed is None or "output" not in parsed:
            digest = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:12]
            n_lines = content.count("\n") + 1
            preview = content[:240].replace("\n", " ")
            return (
                f"[PRUNED_OBSERVATION lines={n_lines} chars={len(content)} sha256={digest}] "
                f"{preview} ..."
            )

        raw_out = str(parsed.get("output") or "")
        if len(raw_out) < 320:
            return content
        digest = hashlib.sha256(raw_out.encode("utf-8", errors="replace")).hexdigest()[:12]
        out_lines = raw_out.splitlines()
        head_preview = " | ".join(ln.strip() for ln in out_lines[:2] if ln.strip())[:220]
        tail_preview = (
            out_lines[-1].strip()[:120] if len(out_lines) > 2 and out_lines[-1].strip() else ""
        )
        tname = str(parsed.get("tool_name") or "tool")
        compact_payload = {
            "tool_name": tname,
            "ok": parsed.get("ok", True),
            "step_index": parsed.get("step_index", 0),
            "pruned": True,
            "output_lines": len(out_lines),
            "output_chars": len(raw_out),
            "output_sha256_12": digest,
            "error": parsed.get("error"),
            "digest": (
                f"[PRUNED_OBSERVATION tool={tname} lines={len(out_lines)} "
                f"chars={len(raw_out)} sha256={digest}] "
                f"{head_preview}" + (f" ... {tail_preview}" if tail_preview else "")
            ),
        }
        pruned_block = (
            f'<tool_response name="{tname}">\n'
            f"{json.dumps(compact_payload, indent=2)}\n"
            "</tool_response>"
        )
        if header_lines:
            return "\n".join(header_lines[:2]) + "\n" + pruned_block
        return pruned_block

    def compact_stage_a_prune_observations(self, *, turn_index: int) -> dict[str, Any] | None:
        """Stage A: Losslessly prune bulky older tool outputs while keeping recent turns verbatim."""
        tokens_before = self.estimated_tokens()
        keep_tail = self.keep_recent_turns * 2
        prune_end = len(self.messages) - keep_tail
        if prune_end <= self._pinned_prefix_count:
            return None

        pruned_count = 0
        for idx in range(self._pinned_prefix_count, prune_end):
            msg = self.messages[idx]
            if msg.get("role") == "user":
                old_c = msg.get("content", "")
                new_c = self._prune_observation_text(old_c)
                if len(new_c) < len(old_c):
                    msg["content"] = new_c
                    pruned_count += 1

        tokens_after = self.estimated_tokens()
        if pruned_count == 0 or tokens_after >= tokens_before:
            return None

        saved = max(0, tokens_before - tokens_after)
        event = {
            "compaction_index": self.compaction_count + 1,
            "stage": "stage_a_prune",
            "trigger": "auto_stage_a",
            "turn_index": turn_index,
            "pruned_messages": pruned_count,
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "tokens_saved": saved,
            "reduction_pct": round(100.0 * saved / max(1, tokens_before), 2),
        }
        self.compaction_events.append(event)
        return event

    def _build_compacted_checkpoint_messages(
        self,
        *,
        working_memory_summary: str,
        next_hypothesis: str,
        trigger: str,
        tokens_before: int,
        remaining_sec: float,
        time_budget_sec: float,
        difficulty_tier: str,
        turn_index: int,
        remaining_probes: int | None,
        probe_budget: int | None,
        extra_tail_block: str = "",
        keep_recent_messages: list[dict[str, str]] | None = None,
    ) -> tuple[list[dict[str, str]], int]:
        """Construct clean alternating-role compacted prompt messages preserving pinned RE state."""
        comp_idx = self.compaction_count + 1
        summary_lines = [working_memory_summary.strip()] if working_memory_summary.strip() else []
        if self.failed_hypotheses:
            failed_bullets = "\n".join(f"- [avoid] {h}" for h in self.failed_hypotheses)
            summary_lines.append(f"Failed hypotheses to avoid:\n{failed_bullets}")
        combined_summary = "\n\n".join(summary_lines)

        def _render(tok_est_after: int, tail_msgs: list[dict[str, str]]) -> list[dict[str, str]]:
            mem_block = format_compacted_working_memory(
                working_memory_summary=combined_summary,
                confirmed_facts=self.confirmed_facts,
                next_hypothesis=next_hypothesis,
                abi_header=self.abi_header,
                initial_summary=self.initial_summary,
                workspace_files=self.workspace_files,
                notes_md=self.notes_md,
                latest_draft_c=self.best_draft.c_code or None,
                latest_check_report=self.best_draft.last_check_report or None,
                compaction_index=comp_idx,
                tokens_before=tokens_before,
                tokens_after=tok_est_after,
                trigger=trigger,
            )
            header = format_agent_status_header(
                remaining_sec=remaining_sec,
                time_budget_sec=time_budget_sec,
                difficulty_tier=difficulty_tier,
                context_tokens_used=tok_est_after,
                max_context_tokens=self.max_context_tokens,
                turn_index=turn_index,
                remaining_probes=remaining_probes,
                probe_budget=probe_budget,
                workspace_files=self.workspace_files,
                best_draft_status=self.best_draft.status_summary(),
                compaction_count=comp_idx,
            )
            user_content = f"{header}\n\n{mem_block}"
            if extra_tail_block:
                user_content = f"{user_content}\n\n{extra_tail_block}"

            rebuilt: list[dict[str, str]] = []
            if self._system_message is not None and self.supports_system_role:
                rebuilt.append(dict(self._system_message))
                rebuilt.append({"role": "user", "content": user_content})
            else:
                rebuilt.append(
                    {
                        "role": "user",
                        "content": f"{AGENTIC_RED_SYSTEM_PROMPT}\n\n{user_content}",
                    }
                )

            if tail_msgs:
                # Guarantee strict user -> assistant -> user alternation for Jinja templates.
                cleaned_tail = [dict(m) for m in tail_msgs]
                while cleaned_tail and cleaned_tail[0].get("role") == "user":
                    cleaned_tail.pop(0)
                rebuilt.extend(cleaned_tail)
            return rebuilt

        tail = list(keep_recent_messages or [])
        draft_msgs = _render(0, tail)
        tok_after = estimate_messages_tokens(draft_msgs)
        # If keeping bulky recent turns leaves us above 50% of pre-compaction size, drop tail
        # cleanly so Stage-B / explicit compaction achieves genuine >50% reduction!
        if tail and tok_after > int(0.5 * tokens_before):
            tail = []
            draft_msgs = _render(0, tail)
            tok_after = estimate_messages_tokens(draft_msgs)
        final_msgs = _render(tok_after, tail)
        return final_msgs, estimate_messages_tokens(final_msgs)

    async def compact_stage_b_llm_fold(
        self,
        llm_fold_fn: Callable[[list[dict[str, str]], float], Awaitable[str]],
        *,
        remaining_sec: float,
        time_budget_sec: float,
        difficulty_tier: str,
        turn_index: int,
        remaining_probes: int | None,
        probe_budget: int | None,
    ) -> dict[str, Any]:
        """Stage B: Call live LLM to synthesize ``<compacted_working_memory>`` and reset history."""
        tokens_before = self.estimated_tokens()

        # Build bounded transcript excerpt of older messages for the summarizer LLM.
        excerpt_chunks: list[str] = []
        excerpt_budget_chars = 24000
        used_chars = 0
        for msg in self.messages[self._pinned_prefix_count :]:
            role = msg.get("role", "user").upper()
            piece = f"[{role}]\n{msg.get('content', '')[:2400]}"
            if used_chars + len(piece) > excerpt_budget_chars:
                break
            excerpt_chunks.append(piece)
            used_chars += len(piece)
        transcript_excerpt = "\n\n".join(excerpt_chunks) or "(prior multi-turn observations)"

        summ_messages = build_compaction_summarizer_messages(
            abi_header=self.abi_header,
            initial_summary=self.initial_summary,
            transcript_excerpt=transcript_excerpt,
            latest_draft_c=self.best_draft.c_code or None,
            remaining_sec=remaining_sec,
            time_budget_sec=time_budget_sec,
        )

        llm_summary_text = ""
        fold_timeout = max(2.0, min(30.0, remaining_sec * 0.35 if remaining_sec > 0 else 5.0))
        try:
            llm_summary_text = await llm_fold_fn(summ_messages, fold_timeout)
        except Exception as exc:
            logger.warning("Stage-B LLM compaction fold failed (%s); using deterministic fallback.", exc)

        parsed = _safe_parse_json_dict(llm_summary_text) if llm_summary_text else None
        if parsed is not None:
            summary = str(
                parsed.get("working_memory_summary")
                or parsed.get("summary")
                or self.working_memory_summary
                or f"Folded prior analysis for `{self.exported_symbol}`."
            )
            facts = parsed.get("confirmed_facts") or parsed.get("facts") or []
            failed = parsed.get("failed_hypotheses") or []
            next_hyp = str(parsed.get("next_hypothesis") or parsed.get("next_step") or "")
            if isinstance(facts, list):
                self._merge_facts_and_hypotheses(facts=[str(x) for x in facts])
            if isinstance(failed, list):
                self._merge_facts_and_hypotheses(failed=[str(x) for x in failed])
        else:
            summary = (
                llm_summary_text.strip()[:2048]
                if llm_summary_text.strip()
                else (
                    self.working_memory_summary
                    or f"Automatically folded prior multi-turn RE history for `{self.exported_symbol}`."
                )
            )
            next_hyp = (
                "Verify latest candidate C with compile_and_check_c or submit_final_c."
            )

        self.working_memory_summary = summary

        # Keep at most 1 recent assistant/user turn if compact; helper drops tail if >50% of before.
        keep_tail = self.messages[-2:] if len(self.messages) >= self._pinned_prefix_count + 2 else []
        rebuilt, tokens_after = self._build_compacted_checkpoint_messages(
            working_memory_summary=summary,
            next_hypothesis=next_hyp,
            trigger="auto_stage_b",
            tokens_before=tokens_before,
            remaining_sec=remaining_sec,
            time_budget_sec=time_budget_sec,
            difficulty_tier=difficulty_tier,
            turn_index=turn_index,
            remaining_probes=remaining_probes,
            probe_budget=probe_budget,
            keep_recent_messages=keep_tail,
        )
        self.messages = rebuilt
        self._pinned_prefix_count = 2 if (self._system_message and self.supports_system_role) else 1

        # Start a fresh RL segment anchored at the new compacted prompt.
        self.trajectory_segments.append(
            [
                {
                    "role": m["role"],
                    "content": m["content"],
                    "is_assistant": m["role"] == "assistant",
                    "turn_index": turn_index,
                }
                for m in self.messages
            ]
        )

        saved = max(0, tokens_before - tokens_after)
        event = {
            "compaction_index": self.compaction_count + 1,
            "stage": "stage_b_llm_fold",
            "trigger": "auto_stage_b",
            "turn_index": turn_index,
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "tokens_saved": saved,
            "reduction_pct": round(100.0 * saved / max(1, tokens_before), 2),
            "used_llm_fold": bool(llm_summary_text.strip()),
        }
        self.compaction_events.append(event)
        return event

    def apply_agent_compact_context(
        self,
        arguments: dict[str, Any],
        *,
        remaining_sec: float,
        time_budget_sec: float,
        difficulty_tier: str,
        turn_index: int,
        remaining_probes: int | None,
        probe_budget: int | None,
    ) -> tuple[str, dict[str, Any]]:
        """Handle explicit agent-invoked ``compact_context`` meta-tool call."""
        tokens_before = self.estimated_tokens()

        summary = str(
            arguments.get("working_memory_summary")
            or arguments.get("summary")
            or self.working_memory_summary
            or f"Compacted working memory for `{self.exported_symbol}`."
        ).strip()
        raw_facts = arguments.get("confirmed_facts") or arguments.get("facts") or []
        raw_failed = arguments.get("failed_hypotheses") or []
        next_hyp = str(
            arguments.get("next_hypothesis") or arguments.get("next_step") or ""
        ).strip()
        if isinstance(raw_facts, str):
            raw_facts = [raw_facts]
        if isinstance(raw_failed, str):
            raw_failed = [raw_failed]
        self._merge_facts_and_hypotheses(
            facts=[str(x) for x in raw_facts] if isinstance(raw_facts, list) else (),
            failed=[str(x) for x in raw_failed] if isinstance(raw_failed, list) else (),
        )
        if arguments.get("notes_md"):
            self.notes_md = str(arguments["notes_md"]).strip()
        self.working_memory_summary = summary

        comp_idx = self.compaction_count + 1
        preserved = ["abi.h", "binary_digest", "workspace_files", "confirmed_facts"]
        if self.best_draft.c_code:
            preserved.append("latest_draft_c")
        if self.notes_md:
            preserved.append("notes.md")

        # Build checkpoint + compact_context tool ack cleanly in one user message to maintain strict
        # role alternation across Qwen3 / DeepSeek-R1 / Gemma-4 chat templates.
        pre_ack = format_compact_context_response(
            compaction_index=comp_idx,
            tokens_before=tokens_before,
            tokens_after=0,
            preserved_items=preserved,
        )
        _est_rebuilt, est_tokens_after = self._build_compacted_checkpoint_messages(
            working_memory_summary=summary,
            next_hypothesis=next_hyp,
            trigger="agent_tool",
            tokens_before=tokens_before,
            remaining_sec=remaining_sec,
            time_budget_sec=time_budget_sec,
            difficulty_tier=difficulty_tier,
            turn_index=turn_index,
            remaining_probes=remaining_probes,
            probe_budget=probe_budget,
            extra_tail_block=pre_ack,
        )
        tail_ack = format_compact_context_response(
            compaction_index=comp_idx,
            tokens_before=tokens_before,
            tokens_after=est_tokens_after,
            preserved_items=preserved,
        )
        rebuilt, tokens_after = self._build_compacted_checkpoint_messages(
            working_memory_summary=summary,
            next_hypothesis=next_hyp,
            trigger="agent_tool",
            tokens_before=tokens_before,
            remaining_sec=remaining_sec,
            time_budget_sec=time_budget_sec,
            difficulty_tier=difficulty_tier,
            turn_index=turn_index,
            remaining_probes=remaining_probes,
            probe_budget=probe_budget,
            extra_tail_block=tail_ack,
        )
        ack_final = format_compact_context_response(
            compaction_index=comp_idx,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            preserved_items=preserved,
            remaining_sec=remaining_sec,
            time_budget_sec=time_budget_sec,
            difficulty_tier=difficulty_tier,
            max_context_tokens=self.max_context_tokens,
            turn_index=turn_index,
            remaining_probes=remaining_probes,
            probe_budget=probe_budget,
            workspace_files=self.workspace_files,
            best_draft_status=self.best_draft.status_summary(),
        )
        self.messages = rebuilt
        self._pinned_prefix_count = 2 if (self._system_message and self.supports_system_role) else 1

        turn_rec = {
            "role": "tool",
            "tool_name": COMPACT_CONTEXT_TOOL_NAME,
            "content": ack_final,
            "is_assistant": False,
            "turn_index": turn_index,
        }
        self.all_turns.append(turn_rec)
        self.trajectory_segments.append(
            [
                {
                    "role": m["role"],
                    "content": m["content"],
                    "is_assistant": False,
                    "turn_index": turn_index,
                }
                for m in self.messages
            ]
        )

        saved = max(0, tokens_before - tokens_after)
        event = {
            "compaction_index": comp_idx,
            "stage": "agent_tool",
            "trigger": "tool",
            "turn_index": turn_index,
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "tokens_saved": saved,
            "reduction_pct": round(100.0 * saved / max(1, tokens_before), 2),
        }
        self.compaction_events.append(event)
        return ack_final, event


def _extract_http_error_detail(resp: httpx.Response) -> str:
    """Extract a concise diagnostic string from a non-2xx ``httpx.Response``."""
    try:
        payload = resp.json()
        if isinstance(payload, dict) and payload.get("detail") is not None:
            return str(payload["detail"])
    except Exception:  # noqa: BLE001
        pass
    return resp.text[:400]


def _is_unknown_tool_http_error(tool_name: str, status_code: int, detail: str) -> bool:
    """Return True when HTTP 400/404 on ``/v1/session/red/tool`` indicates an unknown tool name."""
    if status_code not in {400, 404}:
        return False
    detail_lower = detail.lower()
    is_session_error = "session" in detail_lower and any(
        marker in detail_lower for marker in ("expired", "closed", "unknown or expired")
    )
    if is_session_error:
        return False
    if "unknown" in detail_lower and "tool" in detail_lower:
        return True
    return tool_name.strip() not in AGENTIC_RED_TOOLS


def _synthetic_unknown_tool_response(
    request: RedToolCallRequest,
    *,
    detail: str = "",
    status_code: int | None = None,
) -> RedToolCallResponse:
    """Build a non-fatal ``RedToolCallResponse(ok=False)`` so the agent can self-correct."""
    available = ", ".join(AGENTIC_RED_TOOLS)
    if status_code is not None and detail:
        suffix = f" (verifier HTTP {status_code}: {detail[:200]})"
    elif detail:
        suffix = f" ({detail[:200]})"
    else:
        suffix = ""
    meta: dict[str, Any] = {"synthetic_unknown_tool": True}
    if status_code is not None:
        meta["http_status"] = status_code
    return RedToolCallResponse(
        session_id=request.session_id,
        tool_name=request.tool_name,
        ok=False,
        output="",
        error=f"Unknown tool {request.tool_name!r}. Available tools: {available}.{suffix}",
        remaining_steps=1,
        remaining_probes=0,
        metadata=meta,
    )


class AsyncVerifierClient:
    """Async non-blocking client for concurrent local Docker verifier sessions.

    Uses a native ``httpx.AsyncClient`` (with UDS support & 128 pooled connections)
    when wrapping a real ``VerifierClient``, and cleanly falls back to ``asyncio.to_thread``
    when tests inject a custom ``httpx.MockTransport`` client.
    """

    def __init__(self, verifier: Any, *, max_connections: int = 128) -> None:
        self._sync = verifier
        self._max_connections = max(16, int(max_connections))
        self._async_client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> AsyncVerifierClient:
        if getattr(self._sync, "_owns_client", False):
            uds_path = getattr(self._sync, "uds_path", None)
            transport = httpx.AsyncHTTPTransport(uds=uds_path) if uds_path else None
            effective_base = (
                "http://verifier.local" if uds_path else str(getattr(self._sync, "base_url", ""))
            )
            headers = dict(getattr(self._sync._client, "headers", {}))
            timeout = getattr(self._sync._client, "timeout", httpx.Timeout(120.0))
            self._async_client = httpx.AsyncClient(
                base_url=effective_base,
                headers=headers,
                timeout=timeout,
                transport=transport,
                limits=httpx.Limits(
                    max_connections=self._max_connections,
                    max_keepalive_connections=min(64, self._max_connections),
                ),
            )
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._async_client is not None:
            await self._async_client.aclose()
            self._async_client = None

    async def start_red_session(
        self,
        request: StartRedSessionRequest,
    ) -> StartRedSessionResponse:
        if self._async_client is None:
            return await asyncio.to_thread(self._sync.start_red_session, request)
        resp = await self._async_client.post(
            VERIFIER_ENDPOINTS["red_session_start"],
            json=request.model_dump(mode="json"),
        )
        resp.raise_for_status()
        return StartRedSessionResponse.model_validate(resp.json())

    async def call_red_tool(self, request: RedToolCallRequest) -> RedToolCallResponse:
        if self._async_client is None:
            try:
                return await asyncio.to_thread(self._sync.call_red_tool, request)
            except httpx.HTTPStatusError as exc:
                detail = _extract_http_error_detail(exc.response)
                if _is_unknown_tool_http_error(request.tool_name, exc.response.status_code, detail):
                    return _synthetic_unknown_tool_response(
                        request,
                        detail=detail,
                        status_code=exc.response.status_code,
                    )
                raise
            except KeyError as exc:
                detail = str(exc)
                detail_lower = detail.lower()
                is_session_err = "session" in detail_lower and any(
                    marker in detail_lower for marker in ("expired", "closed", "unknown or expired")
                )
                if not is_session_err and (
                    "tool" in detail_lower or request.tool_name.strip() not in AGENTIC_RED_TOOLS
                ):
                    return _synthetic_unknown_tool_response(request, detail=detail)
                raise
        resp = await self._async_client.post(
            VERIFIER_ENDPOINTS["red_session_tool"],
            json=request.model_dump(mode="json"),
        )
        if resp.status_code in {400, 404}:
            detail = _extract_http_error_detail(resp)
            if _is_unknown_tool_http_error(request.tool_name, resp.status_code, detail):
                return _synthetic_unknown_tool_response(
                    request,
                    detail=detail,
                    status_code=resp.status_code,
                )
        resp.raise_for_status()
        return RedToolCallResponse.model_validate(resp.json())

    async def submit_red_session(
        self,
        request: SubmitRedSessionRequest,
    ) -> VerifyDeobfuscationResponse:
        if self._async_client is None:
            return await asyncio.to_thread(self._sync.submit_red_session, request)
        resp = await self._async_client.post(
            VERIFIER_ENDPOINTS["red_session_submit"],
            json=request.model_dump(mode="json"),
        )
        resp.raise_for_status()
        return VerifyDeobfuscationResponse.model_validate(resp.json())


class AsyncInferenceDispatcher:
    """Async inference dispatcher driving continuous-batching backends without lockstep.

    - Backends with native ``agenerate`` (e.g. ``OpenAICompatBackend``, ``MockInferenceBackend``)
      run directly on the event loop with full concurrency and clean cancellation (no orphan
      ``ThreadPoolExecutor`` zombie HTTP decodes!).
    - ``ColabInferenceBackend`` uses an async micro-batch coalescer so concurrent turns
      from 14–28 live RE episodes naturally pack into single high-throughput GPU batches
      without waiting for slow/tool-bound episodes!
    - Custom sync-only backends without ``agenerate`` fall back to a ``ThreadPoolExecutor``.
    """

    def __init__(
        self,
        backend: InferenceBackend,
        *,
        max_concurrency: int = 64,
        colab_coalesce_ms: float = 50.0,
    ) -> None:
        self.backend = backend
        self.max_concurrency = max(1, int(max_concurrency))
        self._sem = asyncio.Semaphore(self.max_concurrency)
        self._executor: ThreadPoolExecutor | None = None
        self._use_colab_coalescer = backend.backend_kind == "colab" and hasattr(
            backend, "agenerate_batch"
        )
        self._colab_coalesce_sec = max(0.0, float(colab_coalesce_ms) / 1000.0)
        self._pending: list[tuple[InferenceRequest, asyncio.Future[InferenceResponse]]] = []
        self._flush_task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> AsyncInferenceDispatcher:
        if not hasattr(self.backend, "agenerate"):
            self._executor = ThreadPoolExecutor(max_workers=self.max_concurrency)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._flush_task is not None and not self._flush_task.done():
            self._flush_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._flush_task
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
        aclose_fn = getattr(self.backend, "aclose", None)
        if callable(aclose_fn):
            res = aclose_fn()
            if inspect.isawaitable(res):
                await res

    async def _flush_colab_microbatch(self) -> None:
        await asyncio.sleep(self._colab_coalesce_sec)
        batch = self._pending[:]
        self._pending.clear()
        self._flush_task = None
        if not batch:
            return
        reqs = [item[0] for item in batch]
        futs = [item[1] for item in batch]
        try:
            agenerate_batch = getattr(self.backend, "agenerate_batch", None)
            if agenerate_batch is None:
                raise AttributeError(
                    f"Backend {type(self.backend).__name__} does not implement agenerate_batch."
                )
            resps: list[InferenceResponse] = await agenerate_batch(reqs)
            for fut, resp in zip(futs, resps, strict=True):
                if not fut.done():
                    fut.set_result(resp)
        except Exception as exc:
            for fut in futs:
                if not fut.done():
                    fut.set_exception(exc)

    async def generate(
        self,
        request: InferenceRequest,
        *,
        timeout_sec: float | None = None,
    ) -> InferenceResponse:
        if timeout_sec is not None and timeout_sec > 0.0:
            request = request.model_copy(
                update={"metadata": {**request.metadata, "timeout_sec": round(timeout_sec, 3)}}
            )

        async def _run() -> InferenceResponse:
            async with self._sem:
                if self._use_colab_coalescer:
                    loop = asyncio.get_running_loop()
                    fut: asyncio.Future[InferenceResponse] = loop.create_future()
                    self._pending.append((request, fut))
                    if self._flush_task is None or self._flush_task.done():
                        self._flush_task = asyncio.create_task(self._flush_colab_microbatch())
                    return await fut

                agenerate_fn = getattr(self.backend, "agenerate", None)
                if agenerate_fn is not None:
                    resp: InferenceResponse = await agenerate_fn(request)
                    return resp

                loop = asyncio.get_running_loop()
                return await loop.run_in_executor(self._executor, self.backend.generate, request)

        if timeout_sec is not None and timeout_sec > 0.0:
            return await asyncio.wait_for(_run(), timeout=timeout_sec)
        return await _run()


@dataclass
class AgentEpisodeSpec:
    """Input specification for one concurrent Red RE agent episode."""

    task: TargetFunctionSpec
    red_model: ModelSpec
    episode_id: str
    blue_submission: ObfuscationSubmission | None = None
    blue_verification: VerificationResult | None = None
    pass_pipeline: PassPipelineSpec | None = None
    seed: int | None = None
    time_budget_sec: float | None = None
    difficulty_tier: DifficultyTier | None = None
    session_ttl_sec: float | None = None
    max_context_tokens: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class AsyncREAgentRunner:
    """Production async multi-instance agent runner for concurrent RE episodes.

    Executes ``len(specs)`` (e.g. 14–28) independent RE agent episodes concurrently
    with wall-clock time governance, live per-turn clock/context headers, dual-mode
    context compaction, and grace-period auto-submission of verified C drafts.
    """

    def __init__(
        self,
        config: OrchestratorConfig,
        *,
        verifier: Any,
        red_backend: InferenceBackend,
        on_response_telemetry: Callable[[InferenceResponse], dict[str, Any]] | None = None,
        max_concurrent_episodes: int | None = None,
    ) -> None:
        self.config = config
        self.verifier = verifier
        self.red_backend = red_backend
        self._on_response_telemetry = on_response_telemetry
        self.max_concurrent_episodes = max(
            1,
            int(
                max_concurrent_episodes
                if max_concurrent_episodes is not None
                else config.agentic.max_concurrent_episodes
            ),
        )

    def _extract_telemetry(self, resp: InferenceResponse) -> dict[str, Any]:
        if self._on_response_telemetry is not None:
            return self._on_response_telemetry(resp)
        return {
            "request_id": resp.request_id,
            "backend": resp.backend,
            "gpu_tier": resp.gpu_tier,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "latency_ms": resp.latency_ms,
            "tokens_per_sec": resp.tokens_per_sec,
            "peak_vram_gb": resp.peak_vram_gb,
            "estimated_cu_used": resp.estimated_cu_used,
        }

    async def _run_one_episode(
        self,
        spec: AgentEpisodeSpec,
        *,
        avc: AsyncVerifierClient,
        dispatcher: AsyncInferenceDispatcher,
        ep_sem: asyncio.Semaphore,
    ) -> dict[str, Any]:
        async with ep_sem:
            return await self._execute_episode(spec, avc=avc, dispatcher=dispatcher)

    async def _execute_episode(
        self,
        spec: AgentEpisodeSpec,
        *,
        avc: AsyncVerifierClient,
        dispatcher: AsyncInferenceDispatcher,
    ) -> dict[str, Any]:
        ag_cfg = self.config.agentic
        task = spec.task
        red_model = spec.red_model
        episode_id = spec.episode_id
        strategy: PromptStrategy = get_prompt_strategy(red_model)

        effective_toolchain = (
            (spec.pass_pipeline.toolchain if spec.pass_pipeline and spec.pass_pipeline.toolchain else None)
            or (
                spec.blue_submission.toolchain
                if spec.blue_submission is not None and spec.blue_submission.pass_pipeline is not None
                else None
            )
            or (
                "x86_64_clang18_obfpass"
                if spec.pass_pipeline is not None
                else self.config.verifier.toolchain
            )
        )
        effective_ttl_sec = float(
            spec.session_ttl_sec
            if spec.session_ttl_sec is not None
            else (
                ag_cfg.session_ttl_sec
                if ag_cfg.session_ttl_sec is not None
                else DEFAULT_RED_SESSION_TTL_SEC
            )
        )
        explicit_budget = (
            spec.time_budget_sec
            if spec.time_budget_sec is not None
            else ag_cfg.time_budget_sec
        )
        explicit_diff = (
            spec.difficulty_tier
            if spec.difficulty_tier is not None
            else ag_cfg.difficulty_tier
        )

        start_req = StartRedSessionRequest(
            task=task,
            blue_submission=spec.blue_submission,
            blue_verification=spec.blue_verification,
            pass_pipeline=spec.pass_pipeline,
            episode_id=episode_id,
            model_id=red_model.model_id,
            max_steps=ag_cfg.max_steps,
            probe_budget=ag_cfg.probe_budget,
            time_budget_sec=explicit_budget,
            difficulty_tier=explicit_diff,
            time_budget_policy=ag_cfg.time_budget_policy,
            submit_grace_sec=ag_cfg.submit_grace_sec,
            tool_timeout_sec=ag_cfg.tool_timeout_sec,
            session_ttl_sec=effective_ttl_sec,
            allowed_tools=list(ag_cfg.allowed_tools) if ag_cfg.allowed_tools is not None else None,
            toolchain=effective_toolchain,
            sandbox_backend=self.config.verifier.sandbox_backend,
            enable_sanitizers=self.config.verifier.enable_sanitizers,
            plugin_params=dict(self.config.verifier.plugin_params),
        )
        session_resp = await avc.start_red_session(start_req)

        # Wall-clock governance anchored at session start; honor explicit budget override
        # even when talking to lightweight mocked verifiers.
        t0 = time.monotonic()
        time_budget_sec = float(
            explicit_budget if explicit_budget is not None else session_resp.time_budget_sec
        )
        difficulty_tier: DifficultyTier = explicit_diff or session_resp.difficulty_tier
        if (
            session_resp.time_budget_sec != time_budget_sec
            or session_resp.difficulty_tier != difficulty_tier
        ):
            session_resp = session_resp.model_copy(
                update={
                    "time_budget_sec": time_budget_sec,
                    "difficulty_tier": difficulty_tier,
                    "remaining_sec": min(session_resp.remaining_sec, time_budget_sec),
                }
            )
        deadline = t0 + max(0.05, time_budget_sec)
        grace_finalize_sec = min(float(ag_cfg.grace_period_finalize_sec), time_budget_sec * 0.5)

        max_ctx_tokens = int(
            spec.max_context_tokens
            if spec.max_context_tokens is not None
            else min(red_model.max_model_len, self.config.hardware.max_context_tokens)
        )
        initial_messages = strategy.build_agentic_red_messages(
            task,
            session_resp,
            red_model,
            max_context_tokens=max_ctx_tokens,
            remaining_sec=time_budget_sec,
        )
        ctx = AgentContextManager(
            initial_messages=initial_messages,
            abi_header=session_resp.abi_header,
            initial_summary=session_resp.initial_summary,
            exported_symbol=task.exported_symbol,
            task_id=task.task_id,
            max_context_tokens=max_ctx_tokens,
            supports_system_role=strategy.supports_system_role,
            workspace_files=session_resp.workspace_files,
            compact_trigger_ratio=ag_cfg.compact_trigger_ratio,
            compact_stage_b_ratio=ag_cfg.compact_stage_b_ratio,
            keep_recent_turns=ag_cfg.compact_keep_recent_turns,
            safety_margin_tokens=ag_cfg.context_safety_margin_tokens,
            min_turn_max_tokens=ag_cfg.min_turn_max_tokens,
        )

        tool_steps = 0
        tool_cost = 0.0
        tool_trace: list[dict[str, Any]] = []
        last_completion = ""
        last_trace: str | None = None
        recovered_c = ""
        latest_disk_draft = ""
        auto_submitted = False
        timed_out = False
        remaining_probes: int | None = session_resp.probe_budget
        total_prompt_tokens = 0
        total_comp_tokens = 0
        total_latency_ms = 0.0
        total_cu = 0.0
        peak_vrams: list[float] = []
        tps_vals: list[float] = []
        plugin_overrides = strategy.format_request_overrides(red_model)

        async def _llm_fold_callback(
            fold_messages: list[dict[str, str]],
            fold_timeout_sec: float,
        ) -> str:
            fold_req = InferenceRequest(
                request_id=f"{episode_id}-compact-{ctx.compaction_count + 1}",
                task_id=task.task_id,
                role="red",
                model=red_model,
                prompt_strategy=strategy.name,
                messages=fold_messages,
                temperature=0.2,
                top_p=0.95,
                max_tokens=2048,
                n=1,
                seed=spec.seed if spec.seed is not None else self.config.generation.seed,
                plugin_params=plugin_overrides,
                metadata={
                    "exported_symbol": task.exported_symbol,
                    "abi_header": session_resp.abi_header,
                    "compaction_fold": True,
                    "session_id": session_resp.session_id,
                },
            )
            fold_resp = await dispatcher.generate(fold_req, timeout_sec=fold_timeout_sec)
            tel = self._extract_telemetry(fold_resp)
            nonlocal total_prompt_tokens, total_comp_tokens, total_latency_ms, total_cu
            total_prompt_tokens += int(tel["prompt_tokens"])
            total_comp_tokens += int(tel["completion_tokens"])
            total_latency_ms += float(tel["latency_ms"])
            total_cu += float(tel["estimated_cu_used"])
            return fold_resp.completions[0] if fold_resp.completions else ""

        submitted = False
        try:
            for turn_idx in range(ag_cfg.max_steps):
                remaining_sec = max(0.0, deadline - time.monotonic())
                if remaining_sec <= 0.0:
                    timed_out = True
                    break

                # Automatic dual-stage context compaction before issuing next turn.
                if ag_cfg.enable_context_compaction and ctx.should_compact():
                    ctx.compact_stage_a_prune_observations(turn_index=turn_idx)
                    stage_b_thresh = int(ag_cfg.compact_stage_b_ratio * ctx.max_context_tokens)
                    if ctx.estimated_tokens() >= stage_b_thresh:
                        await ctx.compact_stage_b_llm_fold(
                            _llm_fold_callback,
                            remaining_sec=max(0.0, deadline - time.monotonic()),
                            time_budget_sec=time_budget_sec,
                            difficulty_tier=difficulty_tier,
                            turn_index=turn_idx + 1,
                            remaining_probes=remaining_probes,
                            probe_budget=session_resp.probe_budget,
                        )
                        remaining_sec = max(0.0, deadline - time.monotonic())
                        if remaining_sec <= 0.0:
                            timed_out = True
                            break

                turn_max_tokens = ctx.compute_dynamic_max_tokens(
                    configured_max_tokens=self.config.generation.max_tokens
                )
                req = InferenceRequest(
                    request_id=f"{episode_id}-t{turn_idx}",
                    task_id=task.task_id,
                    role="red",
                    model=red_model,
                    prompt_strategy=strategy.name,
                    messages=list(ctx.messages),
                    temperature=self.config.generation.temperature,
                    top_p=self.config.generation.top_p,
                    max_tokens=turn_max_tokens,
                    n=1,
                    seed=(spec.seed + turn_idx) if spec.seed is not None else self.config.generation.seed,
                    stop=list(self.config.generation.stop),
                    thinking_budget_tokens=red_model.thinking_budget_tokens,
                    budget_forcing_tokens=(
                        red_model.budget_forcing_tokens
                        if red_model.budget_forcing_tokens is not None
                        else self.config.generation.budget_forcing_tokens
                    ),
                    plugin_params=plugin_overrides,
                    metadata={
                        "exported_symbol": task.exported_symbol,
                        "abi_header": session_resp.abi_header,
                        "agentic": True,
                        "session_id": session_resp.session_id,
                        "turn_index": turn_idx,
                        "remaining_sec": round(remaining_sec, 3),
                        "time_budget_sec": round(time_budget_sec, 3),
                        "difficulty_tier": difficulty_tier,
                        "context_tokens_used": ctx.estimated_tokens(),
                        "max_context_tokens": ctx.max_context_tokens,
                    },
                )

                try:
                    resp = await dispatcher.generate(req, timeout_sec=remaining_sec)
                except TimeoutError:
                    timed_out = True
                    break
                except Exception as gen_exc:
                    if "maximum context length" in str(gen_exc).lower():
                        # Emergency compaction recovery if real tokenizer exceeded conservative estimate
                        ctx.compact_stage_a_prune_observations(turn_index=turn_idx)
                        await ctx.compact_stage_b_llm_fold(
                            _llm_fold_callback,
                            remaining_sec=max(0.0, deadline - time.monotonic()),
                            time_budget_sec=time_budget_sec,
                            difficulty_tier=difficulty_tier,
                            turn_index=turn_idx + 1,
                            remaining_probes=remaining_probes,
                            probe_budget=session_resp.probe_budget,
                        )
                        remaining_sec = max(0.0, deadline - time.monotonic())
                        if remaining_sec <= 0.0:
                            timed_out = True
                            break
                        retry_max_tok = ctx.compute_dynamic_max_tokens(
                            configured_max_tokens=self.config.generation.max_tokens
                        )
                        req = req.model_copy(update={"messages": list(ctx.messages), "max_tokens": retry_max_tok})
                        try:
                            resp = await dispatcher.generate(req, timeout_sec=remaining_sec)
                        except TimeoutError:
                            timed_out = True
                            break
                    else:
                        raise

                tel = self._extract_telemetry(resp)
                total_prompt_tokens += int(tel["prompt_tokens"])
                total_comp_tokens += int(tel["completion_tokens"])
                total_latency_ms += float(tel["latency_ms"])
                total_cu += float(tel["estimated_cu_used"])
                if tel["peak_vram_gb"] is not None:
                    peak_vrams.append(float(tel["peak_vram_gb"]))
                if tel["tokens_per_sec"]:
                    tps_vals.append(float(tel["tokens_per_sec"]))

                completion = resp.completions[0] if resp.completions else ""
                last_completion = completion
                trace_from_text, extracted_c = strategy.extract_code(completion)
                last_trace = (
                    resp.reasoning_traces[0]
                    if resp.reasoning_traces and resp.reasoning_traces[0]
                    else trace_from_text
                )

                full_completion = (
                    f"<think>\n{last_trace}\n</think>\n{completion}".strip()
                    if (last_trace and "<think>" not in completion.lower())
                    else completion
                )
                asst_msg_content = full_completion
                if ag_cfg.prune_prior_thoughts and last_trace and "<think>" in full_completion.lower():
                    asst_msg_content = completion or full_completion.split("</think>", 1)[-1].strip()
                ctx.append_assistant_turn(
                    full_completion,
                    prompt_content=asst_msg_content,
                    turn_index=turn_idx + 1,
                )

                tool_call = strategy.parse_tool_call(completion)
                if tool_call is not None and tool_call.name == "submit_final_c":
                    recovered_c = str(
                        tool_call.arguments.get("c_code")
                        or tool_call.arguments.get("recovered_c_code")
                        or tool_call.arguments.get("code")
                        or extracted_c
                        or ""
                    )
                    tool_trace.append(
                        {
                            "step_index": turn_idx,
                            "tool_name": "submit_final_c",
                            "ok": True,
                            "tool_cost": 0.0,
                        }
                    )
                    break

                # Native agent-invoked compact_context meta-tool (does not consume verifier steps).
                if tool_call is not None and tool_call.name == COMPACT_CONTEXT_TOOL_NAME:
                    rem_now = max(0.0, deadline - time.monotonic())
                    _ack, comp_ev = ctx.apply_agent_compact_context(
                        tool_call.arguments,
                        remaining_sec=rem_now,
                        time_budget_sec=time_budget_sec,
                        difficulty_tier=difficulty_tier,
                        turn_index=turn_idx + 2,
                        remaining_probes=remaining_probes,
                        probe_budget=session_resp.probe_budget,
                    )
                    tool_trace.append(
                        {
                            "step_index": turn_idx,
                            "tool_name": COMPACT_CONTEXT_TOOL_NAME,
                            "ok": True,
                            "tool_cost": 0.0,
                            "tokens_before": comp_ev["tokens_before"],
                            "tokens_after": comp_ev["tokens_after"],
                            "tokens_saved": comp_ev["tokens_saved"],
                        }
                    )
                    if rem_now <= 0.0:
                        timed_out = True
                        break
                    continue

                if tool_call is not None:
                    rem_before_tool = max(0.0, deadline - time.monotonic())
                    if rem_before_tool <= 0.0:
                        timed_out = True
                        break

                    # Grace-period finalization: if we are already inside the grace window with a
                    # verified draft from compile_and_check_c and the agent tried another non-submit
                    # exploratory tool, stop exploring and auto-submit the verified draft!
                    if (
                        grace_finalize_sec > 0.0
                        and rem_before_tool <= grace_finalize_sec
                        and ctx.best_draft.c_code
                        and ctx.best_draft.compiled
                        and tool_call.name != "compile_and_check_c"
                    ):
                        timed_out = True
                        break

                    eff_tool_timeout = min(
                        float(ag_cfg.tool_timeout_sec),
                        max(1.0, rem_before_tool),
                    )
                    tool_req = RedToolCallRequest(
                        session_id=session_resp.session_id,
                        tool_name=tool_call.name,
                        arguments=tool_call.arguments,
                        timeout_sec=eff_tool_timeout,
                    )
                    try:
                        tool_resp = await avc.call_red_tool(tool_req)
                    except httpx.HTTPStatusError as exc:
                        detail = _extract_http_error_detail(exc.response)
                        if _is_unknown_tool_http_error(
                            tool_call.name, exc.response.status_code, detail
                        ):
                            tool_resp = _synthetic_unknown_tool_response(
                                tool_req,
                                detail=detail,
                                status_code=exc.response.status_code,
                            )
                        else:
                            raise
                    is_synthetic_unknown = bool(tool_resp.metadata.get("synthetic_unknown_tool"))
                    tool_steps += 1
                    tool_cost = round(tool_cost + float(tool_resp.tool_cost), 6)
                    if is_synthetic_unknown:
                        eff_rem_steps = max(0, ag_cfg.max_steps - tool_steps)
                        eff_rem_probes = (
                            remaining_probes
                            if remaining_probes is not None
                            else session_resp.probe_budget
                        )
                        now_syn = time.monotonic()
                        tool_resp = tool_resp.model_copy(
                            update={
                                "step_index": tool_steps,
                                "remaining_steps": eff_rem_steps,
                                "remaining_probes": eff_rem_probes,
                                "difficulty_tier": difficulty_tier,
                                "time_budget_sec": round(time_budget_sec, 3),
                                "elapsed_sec": round(max(0.0, now_syn - t0), 3),
                                "remaining_sec": round(max(0.0, deadline - now_syn), 3),
                                "workspace_files": list(ctx.workspace_files),
                                "best_draft_status": ctx.best_draft.status_summary(),
                            }
                        )
                    else:
                        remaining_probes = tool_resp.remaining_probes
                        ctx.update_workspace_files(tool_resp.workspace_files)

                    if tool_call.name == "compile_and_check_c":
                        cand_c = str(
                            tool_call.arguments.get("c_code")
                            or tool_call.arguments.get("code")
                            or latest_disk_draft
                            or ""
                        )
                        ctx.best_draft.update_from_compile_check(
                            cand_c,
                            tool_resp,
                            turn_index=turn_idx + 1,
                        )
                    elif tool_call.name == "inspect_binary" and tool_resp.ok and tool_resp.output.strip():
                        insp_mode = str(tool_call.arguments.get("mode", "")).strip().lower()
                        if insp_mode == "notes":
                            ctx.notes_md = tool_resp.output.strip()[:4096]
                        elif insp_mode == "draft":
                            latest_disk_draft = tool_resp.output.strip()

                    rem_after_tool = max(0.0, deadline - time.monotonic())
                    tool_trace.append(
                        {
                            "step_index": tool_resp.step_index or tool_steps,
                            "tool_name": tool_call.name,
                            "arguments": tool_call.arguments,
                            "ok": tool_resp.ok,
                            "elapsed_ms": tool_resp.elapsed_ms,
                            "tool_cost": tool_resp.tool_cost,
                            "remaining_steps": tool_resp.remaining_steps,
                            "remaining_probes": tool_resp.remaining_probes,
                            "remaining_sec": round(rem_after_tool, 2),
                            "truncated": tool_resp.truncated,
                            "error": tool_resp.error,
                        }
                    )

                    # Estimate context tokens including this new observation accurately.
                    obs_est_tokens = ctx.estimated_tokens() + estimate_tokens(tool_resp.output) + 64
                    eff_draft_status = tool_resp.best_draft_status or ctx.best_draft.status_summary()
                    formatted_obs = strategy.format_tool_response(
                        tool_call.name,
                        tool_resp,
                        max_output_chars=ag_cfg.max_tool_output_chars,
                        remaining_sec=rem_after_tool,
                        time_budget_sec=time_budget_sec,
                        difficulty_tier=difficulty_tier,
                        context_tokens_used=obs_est_tokens,
                        max_context_tokens=ctx.max_context_tokens,
                        turn_index=turn_idx + 2,
                        probe_budget=session_resp.probe_budget,
                        compaction_count=ctx.compaction_count,
                        workspace_files=ctx.workspace_files,
                        best_draft_status=eff_draft_status,
                    )
                    ctx.append_tool_observation(
                        tool_call.name,
                        formatted_obs,
                        turn_index=turn_idx + 1,
                    )
                    if tool_resp.time_expired or rem_after_tool <= 0.0:
                        timed_out = True
                        break
                    if tool_resp.remaining_steps <= 0:
                        break
                    continue

                # No tool call emitted: ONLY take the zero-tool System-1 direct-C shortcut when
                # no tool-call markup was attempted AND extracted_c defines exported_symbol.
                completion_lower = completion.lower()
                has_tool_call_markup = (
                    "<tool_call" in completion_lower
                    or "<function=" in completion_lower
                    or "<|call:" in completion_lower
                )
                if (
                    not has_tool_call_markup
                    and "{" in extracted_c
                    and "}" in extracted_c
                    and task.exported_symbol in extracted_c
                ):
                    recovered_c = extracted_c
                    break

                rem_now = max(0.0, deadline - time.monotonic())
                if rem_now <= 0.0:
                    timed_out = True
                    break
                clock_hdr = format_agent_status_header(
                    remaining_sec=rem_now,
                    time_budget_sec=time_budget_sec,
                    difficulty_tier=difficulty_tier,
                    context_tokens_used=ctx.estimated_tokens(),
                    max_context_tokens=ctx.max_context_tokens,
                    turn_index=turn_idx + 2,
                    remaining_probes=remaining_probes,
                    probe_budget=session_resp.probe_budget,
                    workspace_files=ctx.workspace_files,
                    best_draft_status=ctx.best_draft.status_summary(),
                    compaction_count=ctx.compaction_count,
                )
                if has_tool_call_markup:
                    reminder_body = (
                        "Your `<tool_call>` had a syntax/JSON parsing error and could not be executed. "
                        'Emit valid JSON inside `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` '
                        "(escape newlines as `\\n` and quotes as `\\\"`), or call `submit_final_c` with clean C11 code."
                    )
                else:
                    reminder_body = (
                        f"No valid `<tool_call>` or complete `{task.exported_symbol}` C function body detected. "
                        "Either invoke a tool (`inspect_binary`, `run_python_analysis`, `probe_emulate`, "
                        "`compile_and_check_c`, `compact_context`) or call `submit_final_c` with clean C11 code."
                    )
                reminder = (
                    f"{clock_hdr}\n"
                    '<tool_response name="orchestrator">\n'
                    f"{reminder_body}\n"
                    "</tool_response>"
                )
                ctx.append_tool_observation("orchestrator", reminder, turn_index=turn_idx + 1)

            # Grace-period auto-finalization: never discard a working verified C draft on timeout,
            # and NEVER feed a raw `<tool_call>` JSON payload to clang as candidate C!
            if not recovered_c:
                if ctx.best_draft.c_code:
                    recovered_c = ctx.best_draft.c_code
                    auto_submitted = True
                elif latest_disk_draft and task.exported_symbol in latest_disk_draft:
                    recovered_c = latest_disk_draft
                    auto_submitted = True
                elif last_completion:
                    _, candidate_extracted = strategy.extract_code(last_completion)
                    stripped = (candidate_extracted or "").lstrip()
                    if (
                        stripped
                        and not stripped.startswith("<tool_call>")
                        and "<tool_call>" not in stripped
                        and task.exported_symbol in stripped
                    ):
                        recovered_c = candidate_extracted
                    if timed_out:
                        auto_submitted = True

            submit_resp = await avc.submit_red_session(
                SubmitRedSessionRequest(
                    session_id=session_resp.session_id,
                    recovered_c_code=recovered_c,
                    episode_id=episode_id,
                    model_id=red_model.model_id,
                    raw_response=last_completion,
                    reasoning_trace=last_trace,
                    compaction_count=ctx.compaction_count,
                    auto_submitted=auto_submitted,
                    plugin_params=dict(self.config.verifier.plugin_params),
                )
            )
            submitted = True
        finally:
            if not submitted:
                # Best-effort cleanup so ephemeral Docker session temp dirs NEVER leak.
                fallback_c = recovered_c or ctx.best_draft.c_code
                with contextlib.suppress(Exception):
                    await avc.submit_red_session(
                        SubmitRedSessionRequest(
                            session_id=session_resp.session_id,
                            recovered_c_code=fallback_c,
                            episode_id=episode_id,
                            model_id=red_model.model_id,
                            compaction_count=ctx.compaction_count,
                            auto_submitted=True,
                        )
                    )

        completed_monotonic = time.monotonic()
        elapsed_sec = round(max(0.0, completed_monotonic - t0), 3)
        remaining_sec_final = round(max(0.0, time_budget_sec - elapsed_sec), 3)

        obf_metrics = session_resp.obfuscated_metrics or (
            spec.blue_verification.candidate_metrics
            if spec.blue_verification is not None
            else task.orig_metrics
        )
        red_sub = DeobfuscationSubmission(
            task_id=task.task_id,
            episode_id=episode_id,
            model_id=red_model.model_id,
            c_code=recovered_c,
            obfuscated_disassembly_sha256=session_resp.obfuscated_disassembly_sha256
            or (obf_metrics.sha256 if obf_metrics else ""),
            obfuscated_metrics=obf_metrics,
            raw_response=last_completion,
            reasoning_trace=last_trace,
            tool_steps=tool_steps,
            tool_cost=tool_cost,
            tool_trace=tool_trace,
            difficulty_tier=difficulty_tier,
            time_budget_sec=time_budget_sec,
            elapsed_sec=elapsed_sec,
            compaction_count=ctx.compaction_count,
        )
        assistant_mask = _build_turn_token_mask(ctx.all_turns)
        agg_telemetry = {
            "session_id": session_resp.session_id,
            "backend": self.red_backend.backend_kind,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_comp_tokens,
            "latency_ms": round(total_latency_ms, 2),
            "tokens_per_sec": round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0,
            "peak_vram_gb": round(max(peak_vrams), 3) if peak_vrams else None,
            "estimated_cu_used": round(total_cu, 6),
            "num_turns": sum(1 for t in ctx.all_turns if t.get("is_assistant")),
            "tool_steps": tool_steps,
            "tool_cost": tool_cost,
            "difficulty_tier": difficulty_tier,
            "time_budget_sec": round(time_budget_sec, 3),
            "elapsed_sec": elapsed_sec,
            "remaining_sec": remaining_sec_final,
            "compaction_count": ctx.compaction_count,
            "auto_submitted": auto_submitted,
            "timed_out": timed_out,
            "best_draft_status": ctx.best_draft.status_summary(),
            "max_context_tokens": ctx.max_context_tokens,
            "completed_at_monotonic": round(completed_monotonic, 6),
        }
        return {
            "episode_id": episode_id,
            "session_id": session_resp.session_id,
            "red_messages": list(ctx.messages),
            "red_turns": list(ctx.all_turns),
            "trajectory_segments": list(ctx.trajectory_segments),
            "assistant_token_mask": assistant_mask,
            "red_completion": last_completion,
            "red_submission": red_sub,
            "red_verification": submit_resp.verification,
            "red_reward": submit_resp.red_reward,
            "blue_reward": submit_resp.blue_reward,
            "tool_steps": tool_steps,
            "tool_cost": tool_cost,
            "tool_trace": tool_trace,
            "difficulty_tier": difficulty_tier,
            "time_budget_sec": time_budget_sec,
            "elapsed_sec": elapsed_sec,
            "remaining_sec": remaining_sec_final,
            "compaction_count": ctx.compaction_count,
            "compaction_events": list(ctx.compaction_events),
            "auto_submitted": auto_submitted,
            "timed_out": timed_out,
            "best_draft_status": ctx.best_draft.status_summary(),
            "completed_at_monotonic": completed_monotonic,
            "red_telemetry": agg_telemetry,
        }

    def _build_error_episode_result(
        self,
        spec: AgentEpisodeSpec,
        exc: BaseException,
    ) -> dict[str, Any]:
        """Construct a schema-valid failed episode payload when an episode raises unexpectedly."""
        ag_cfg = self.config.agentic
        task = spec.task
        eff_tier: DifficultyTier = spec.difficulty_tier or ag_cfg.difficulty_tier or "medium"
        eff_budget = float(
            spec.time_budget_sec
            if spec.time_budget_sec is not None
            else (
                ag_cfg.time_budget_sec
                if ag_cfg.time_budget_sec is not None
                else ag_cfg.time_budget_policy.budget_for_tier(eff_tier)
            )
        )
        eff_budget = max(0.05, eff_budget)
        err_msg = f"{type(exc).__name__}: {exc}"[:600]
        now_mono = time.monotonic()
        obf_metrics = (
            spec.blue_verification.candidate_metrics
            if spec.blue_verification is not None
            else task.orig_metrics
        )
        max_ctx_tokens = int(
            spec.max_context_tokens
            if spec.max_context_tokens is not None
            else min(spec.red_model.max_model_len, self.config.hardware.max_context_tokens)
        )
        red_sub = DeobfuscationSubmission(
            task_id=task.task_id,
            episode_id=spec.episode_id,
            model_id=spec.red_model.model_id,
            c_code="",
            obfuscated_disassembly_sha256=obf_metrics.sha256 if obf_metrics else "",
            obfuscated_metrics=obf_metrics,
            difficulty_tier=eff_tier,
            time_budget_sec=eff_budget,
            elapsed_sec=0.0,
            compaction_count=0,
            metadata={"episode_error": err_msg},
        )
        red_ver = VerificationResult(
            task_id=task.task_id,
            stage="deobfuscation",
            passed=False,
            failure_category="internal_error",
            failure_detail=err_msg,
            compiled=False,
            functional_equivalence=False,
            orig_metrics=task.orig_metrics,
            obf_baseline_metrics=obf_metrics,
            difficulty_tier=eff_tier,
            time_budget_sec=eff_budget,
            elapsed_sec=0.0,
            remaining_sec=eff_budget,
            compaction_count=0,
            metadata={"episode_error": err_msg},
        )
        red_rew = RewardBreakdown(
            role="red",
            total_reward=-1.0,
            sla_passed=False,
            functional_score=0.0,
            notes=[f"episode_error: {err_msg}"],
            metadata={"episode_error": err_msg},
        )
        agg_telemetry = {
            "session_id": "",
            "backend": self.red_backend.backend_kind,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_ms": 0.0,
            "tokens_per_sec": 0.0,
            "peak_vram_gb": None,
            "estimated_cu_used": 0.0,
            "num_turns": 0,
            "tool_steps": 0,
            "tool_cost": 0.0,
            "difficulty_tier": eff_tier,
            "time_budget_sec": round(eff_budget, 3),
            "elapsed_sec": 0.0,
            "remaining_sec": round(eff_budget, 3),
            "compaction_count": 0,
            "auto_submitted": False,
            "timed_out": False,
            "best_draft_status": "none",
            "max_context_tokens": max_ctx_tokens,
            "completed_at_monotonic": round(now_mono, 6),
            "error": err_msg,
        }
        return {
            "episode_id": spec.episode_id,
            "session_id": "",
            "red_messages": [],
            "red_turns": [],
            "trajectory_segments": [],
            "assistant_token_mask": [],
            "red_completion": "",
            "red_submission": red_sub,
            "red_verification": red_ver,
            "red_reward": red_rew,
            "blue_reward": None,
            "tool_steps": 0,
            "tool_cost": 0.0,
            "tool_trace": [],
            "difficulty_tier": eff_tier,
            "time_budget_sec": eff_budget,
            "elapsed_sec": 0.0,
            "remaining_sec": eff_budget,
            "compaction_count": 0,
            "compaction_events": [],
            "auto_submitted": False,
            "timed_out": False,
            "best_draft_status": "none",
            "completed_at_monotonic": now_mono,
            "error": err_msg,
            "red_telemetry": agg_telemetry,
        }

    async def run_episodes_async(
        self,
        specs: Sequence[AgentEpisodeSpec],
    ) -> list[dict[str, Any]]:
        """Execute all ``specs`` concurrently with full async task-level parallelism.

        Individual episode exceptions are isolated via ``return_exceptions=True`` so one
        anomalous episode can never abort concurrent peer episodes in the batch.
        """
        spec_list = list(specs)
        if not spec_list:
            return []

        ep_sem = asyncio.Semaphore(self.max_concurrent_episodes)
        async with (
            AsyncVerifierClient(self.verifier, max_connections=max(64, self.max_concurrent_episodes * 2)) as avc,
            AsyncInferenceDispatcher(
                self.red_backend,
                max_concurrency=max(self.max_concurrent_episodes, self.config.openai_compat.max_concurrency),
            ) as dispatcher,
        ):
            tasks = [
                asyncio.create_task(
                    self._run_one_episode(spec, avc=avc, dispatcher=dispatcher, ep_sem=ep_sem)
                )
                for spec in spec_list
            ]
            raw_results = await asyncio.gather(*tasks, return_exceptions=True)
            results: list[dict[str, Any]] = []
            for spec, res in zip(spec_list, raw_results, strict=True):
                if isinstance(res, BaseException):
                    if isinstance(res, (KeyboardInterrupt, SystemExit)):
                        raise res
                    logger.error(
                        "Agent episode %s (task=%s) failed with unhandled %s: %s",
                        spec.episode_id,
                        spec.task.task_id,
                        type(res).__name__,
                        res,
                        exc_info=res,
                    )
                    results.append(self._build_error_episode_result(spec, res))
                else:
                    results.append(res)
            return results

    def run_episodes(self, specs: Sequence[AgentEpisodeSpec]) -> list[dict[str, Any]]:
        """Synchronous entrypoint running all ``specs`` concurrently in an ``asyncio`` event loop."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.run_episodes_async(specs))
        # Safe fallback if invoked from inside an already-running event loop.
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, self.run_episodes_async(specs)).result()

    async def run_one_async(self, spec: AgentEpisodeSpec) -> dict[str, Any]:
        """Run a single RE agent episode asynchronously."""
        results = await self.run_episodes_async([spec])
        return results[0]

    def run_one(self, spec: AgentEpisodeSpec) -> dict[str, Any]:
        """Run a single RE agent episode synchronously."""
        results = self.run_episodes([spec])
        return results[0]
