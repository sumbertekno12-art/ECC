"""
Loss research and continuous learning support for the forex trading bot.

This module logs losing trade entries, asks GPT to analyze why the trade failed,
then proposes concrete indicator parameter updates to improve the next trade.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from openai import OpenAI

from bot.strategy.signal_generator import IndicatorValues, SignalType

logger = logging.getLogger(__name__)

DEFAULT_LOSS_AUDIT_PATH = os.path.join(os.getcwd(), "loss_audit.jsonl")


@dataclass
class TradeLossEntry:
    """Record of a losing trade entry for auditing and analysis."""
    timestamp: str
    entry_price: float
    exit_price: float
    pnl: float
    signal: SignalType
    confidence: float
    indicators: dict[str, Any]
    indicator_parameters: dict[str, Any]
    trade_metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert the loss entry to a serializable dictionary."""
        return asdict(self)


@dataclass
class LossAnalysis:
    """AI analysis result for a losing trade."""
    root_cause: str
    suggested_parameter_updates: dict[str, float]
    parameter_explanation: str
    recommended_action: str
    raw_response: str

    def to_dict(self) -> dict[str, Any]:
        """Convert the analysis result to a serializable dictionary."""
        return asdict(self)


class LossResearcher:
    """Analyzes losing trades and suggests parameter upgrades."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4",
        audit_path: str = DEFAULT_LOSS_AUDIT_PATH,
    ):
        if api_key is None and os.environ.get("OPENAI_API_KEY") is None:
            self.client = None
            logger.warning(
                "LossResearcher initialized without OpenAI API key; analysis requests will fail until an API key is provided."
            )
        else:
            self.client = OpenAI(api_key=api_key)
        self.model = model
        self.audit_path = audit_path

    def analyze_loss(
        self,
        entry: TradeLossEntry,
    ) -> LossAnalysis:
        """Analyze a losing trade and return analysis plus recommended updates."""
        if self.client is None:
            raise RuntimeError(
                "OpenAI client not initialized. Set OPENAI_API_KEY or provide api_key when creating LossResearcher."
            )
        prompt = self._build_loss_prompt(entry)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert forex trading strategist and quantitative analyst. "
                            "A trade has lost money. Analyze the technical factors, identify the most likely reason, "
                            "and recommend adjustments to the indicator parameters used by the strategy. "
                            "Respond ONLY with valid JSON."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                response_format={"type": "json_object"},
            )

            result_text = response.choices[0].message.content
            result = json.loads(result_text)

            analysis = LossAnalysis(
                root_cause=result.get("root_cause", "Unable to identify a precise root cause."),
                suggested_parameter_updates={
                    k: float(v)
                    for k, v in result.get("suggested_parameter_updates", {}).items()
                    if isinstance(v, (int, float))
                },
                parameter_explanation=result.get("parameter_explanation", ""),
                recommended_action=result.get("recommended_action", ""),
                raw_response=result_text,
            )
        except Exception as e:
            logger.warning("Failed to analyze loss with GPT: %s", e)
            analysis = LossAnalysis(
                root_cause="GPT loss analysis failed.",
                suggested_parameter_updates={},
                parameter_explanation=str(e),
                recommended_action="Retry loss research later.",
                raw_response="",
            )

        self._append_audit(entry, analysis)
        return analysis

    def _build_loss_prompt(self, entry: TradeLossEntry) -> str:
        return f"""
A losing trade has occurred. Analyze the technical trade entry and recommend concrete parameter updates for the next trade.

Entry details:
- Entry price: {entry.entry_price}
- Exit price: {entry.exit_price}
- PnL: {entry.pnl:.6f}
- Signal: {entry.signal.value}
- Confidence: {entry.confidence:.2f}
- Timestamp: {entry.timestamp}

Indicator values at entry:
- EMA: {entry.indicators.get('ema_value')}
- RSI: {entry.indicators.get('rsi_value')}
- MACD Line: {entry.indicators.get('macd_line')}
- MACD Signal: {entry.indicators.get('macd_signal')}
- MACD Histogram: {entry.indicators.get('macd_histogram')}
- Bollinger Bands Upper: {entry.indicators.get('bb_upper')}
- Bollinger Bands Middle: {entry.indicators.get('bb_middle')}
- Bollinger Bands Lower: {entry.indicators.get('bb_lower')}
- Volatility: {entry.indicators.get('volatility_value')}

Current indicator parameters:
{json.dumps(entry.indicator_parameters, indent=2)}

Trade metadata:
{json.dumps(entry.trade_metadata, indent=2)}

Please provide your analysis as JSON only, using this schema:
{{
  "root_cause": "brief description of why the trade lost",
  "suggested_parameter_updates": {{
    "ema_period": number,
    "rsi_period": number,
    "macd_fast": number,
    "macd_slow": number,
    "macd_signal": number,
    "bb_period": number,
    "bb_std": number,
    "volatility_period": number
  }},
  "parameter_explanation": "why these parameter adjustments help",
  "recommended_action": "any other high-level trade execution advice"
}}
"""

    def _append_audit(self, entry: TradeLossEntry, analysis: LossAnalysis) -> None:
        audit_record = {
            "entry": entry.to_dict(),
            "analysis": analysis.to_dict(),
            "recorded_at": datetime.now(tz=timezone.utc).isoformat(),
        }

        try:
            os.makedirs(os.path.dirname(self.audit_path), exist_ok=True)
        except OSError:
            pass

        try:
            with open(self.audit_path, "a", encoding="utf-8") as audit_file:
                audit_file.write(json.dumps(audit_record, default=str) + "\n")
        except OSError as e:
            logger.warning("Failed to write loss audit file %s: %s", self.audit_path, e)
