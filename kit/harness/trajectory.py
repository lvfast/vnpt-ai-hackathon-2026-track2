"""ATIF-v1.8 compatible trajectory logger with response.id tracking.

Writes `self.logs_dir / "trajectory.json"` atomically after every step so
Track 2's contract (every LLM response + response.id logged on disk) is always
satisfied even if a trial is interrupted or times out.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TrajectoryWriter:
    def __init__(
        self,
        logs_dir: Path,
        *,
        session_id: str,
        agent_name: str,
        agent_version: str,
        default_model: str,
    ) -> None:
        self.path = logs_dir / "trajectory.json"
        self.session_id = session_id
        self.agent_name = agent_name
        self.agent_version = agent_version
        self.default_model = default_model
        self.steps: list[dict[str, Any]] = []
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_cached_tokens = 0

    def add_user_step(self, message: str) -> None:
        self.steps.append(
            {
                "step_id": len(self.steps) + 1,
                "timestamp": _utc_now(),
                "source": "user",
                "message": message,
            }
        )
        self.save()

    def add_agent_step(
        self,
        *,
        model_name: str,
        response_id: str,
        message: str | None,
        reasoning_content: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        observations: list[dict[str, Any]] | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
    ) -> None:
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.total_cached_tokens += cached_tokens

        step: dict[str, Any] = {
            "step_id": len(self.steps) + 1,
            "timestamp": _utc_now(),
            "source": "agent",
            "model_name": model_name,
            "message": message or "",
            "metrics": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cached_tokens": cached_tokens,
            },
            "extra": {
                "response_id": response_id,
            },
        }
        if reasoning_content:
            step["reasoning_content"] = reasoning_content
        if tool_calls:
            step["tool_calls"] = tool_calls
        if observations:
            step["observation"] = {"results": observations}

        self.steps.append(step)
        self.save()

    def save(self) -> None:
        payload = {
            "schema_version": "ATIF-v1.8",
            "session_id": self.session_id,
            "agent": {
                "name": self.agent_name,
                "version": self.agent_version,
                "model_name": self.default_model,
            },
            "steps": self.steps,
            "final_metrics": {
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_completion_tokens": self.total_completion_tokens,
                "total_cached_tokens": self.total_cached_tokens,
            },
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)
