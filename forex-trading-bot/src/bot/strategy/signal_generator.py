"""
Signal Generator System with GPT Analysis and Claude Review

This module implements a multi-stage signal generation pipeline:
1. Calculate technical indicators (EMA, RSI, MACD, Bollinger Bands, Volatility)
2. Analyze indicators using GPT API for initial buy/sell signal
3. Review GPT analysis using Claude API as a corrective layer
4. Return final validated signal
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

try:
    import anthropic
except ImportError:  # pragma: no cover
    anthropic = None

import numpy as np
import pandas as pd
from openai import OpenAI

from bot.indicators.indicator_calculations import (
    bollinger_bands,
    ema,
    macd,
    rsi,
    volatility,
)

logger = logging.getLogger(__name__)


class SignalType(Enum):
    """Enumeration for trade signal types."""
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    NEUTRAL = "NEUTRAL"


@dataclass
class IndicatorValues:
    """Container for calculated indicator values."""
    ema_value: float
    rsi_value: float
    macd_line: float
    macd_signal: float
    macd_histogram: float
    bb_upper: float
    bb_middle: float
    bb_lower: float
    volatility_value: float
    timestamp: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert to dictionary for API calls."""
        return asdict(self)


@dataclass
class GPTAnalysis:
    """Container for GPT API analysis results."""
    signal: SignalType
    confidence: float  # 0.0 to 1.0
    reasoning: str
    key_indicators: list[str]
    raw_response: str


@dataclass
class ClaudeReview:
    """Container for Claude API review results."""
    is_valid: bool
    confidence: float  # 0.0 to 1.0
    corrections: str
    final_signal: SignalType
    risk_assessment: str
    raw_response: str


@dataclass
class FinalSignal:
    """Final validated signal after GPT and Claude review."""
    signal: SignalType
    confidence: float
    gpt_signal: SignalType
    claude_signal: SignalType
    gpt_confidence: float
    claude_confidence: float
    indicators: IndicatorValues
    gpt_analysis: str
    claude_review: str


class IndicatorCalculator:
    """Calculates all technical indicators from price data."""

    def __init__(
        self,
        ema_period: int = 12,
        rsi_period: int = 14,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        bb_period: int = 20,
        bb_std: float = 2.0,
        volatility_period: int = 14,
    ):
        """
        Initialize indicator parameters.

        Args:
            ema_period: Period for EMA calculation
            rsi_period: Period for RSI calculation
            macd_fast: Fast EMA period for MACD
            macd_slow: Slow EMA period for MACD
            macd_signal: Signal line period for MACD
            bb_period: Period for Bollinger Bands
            bb_std: Standard deviation multiplier for Bollinger Bands
            volatility_period: Period for volatility calculation
        """
        self.ema_period = ema_period
        self.rsi_period = rsi_period
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.volatility_period = volatility_period

    def update_params(self, **params: float) -> None:
        """Update supported indicator parameters for continuous learning."""
        valid_params = {
            "ema_period",
            "rsi_period",
            "macd_fast",
            "macd_slow",
            "macd_signal",
            "bb_period",
            "bb_std",
            "volatility_period",
        }
        for name, value in params.items():
            if name not in valid_params:
                logger.debug("Ignored unsupported indicator parameter update: %s", name)
                continue
            if not isinstance(value, (int, float)):
                logger.debug("Ignored non-numeric parameter update: %s=%s", name, value)
                continue
            setattr(self, name, int(value) if name != "bb_std" else float(value))
            logger.info("Updated indicator parameter %s = %s", name, getattr(self, name))

    def calculate(self, prices: pd.Series) -> IndicatorValues:
        """
        Calculate all indicators from price series.

        Args:
            prices: Series of price data

        Returns:
            IndicatorValues containing all calculated indicator values

        Raises:
            ValueError: If prices series is too short or invalid
        """
        if len(prices) < max(self.macd_slow, self.bb_period, self.volatility_period):
            raise ValueError("Price series too short for indicator calculation")

        try:
            # Calculate EMA
            ema_result = ema(prices, self.ema_period)
            ema_value = float(ema_result.iloc[-1])

            # Calculate RSI
            rsi_result = rsi(prices, self.rsi_period)
            rsi_value = float(rsi_result.iloc[-1])

            # Calculate MACD
            macd_line, macd_signal, macd_histogram = macd(
                prices,
                fast_period=self.macd_fast,
                slow_period=self.macd_slow,
                signal_period=self.macd_signal,
            )
            macd_line_value = float(macd_line.iloc[-1])
            macd_signal_value = float(macd_signal.iloc[-1])
            macd_histogram_value = float(macd_histogram.iloc[-1])

            # Calculate Bollinger Bands
            bb_upper, bb_middle, bb_lower = bollinger_bands(
                prices,
                period=self.bb_period,
                std_multiplier=self.bb_std,
            )
            bb_upper_value = float(bb_upper.iloc[-1])
            bb_middle_value = float(bb_middle.iloc[-1])
            bb_lower_value = float(bb_lower.iloc[-1])

            # Calculate Volatility
            volatility_result = volatility(prices, self.volatility_period)
            volatility_value = float(volatility_result.iloc[-1])

            return IndicatorValues(
                ema_value=ema_value,
                rsi_value=rsi_value,
                macd_line=macd_line_value,
                macd_signal=macd_signal_value,
                macd_histogram=macd_histogram_value,
                bb_upper=bb_upper_value,
                bb_middle=bb_middle_value,
                bb_lower=bb_lower_value,
                volatility_value=volatility_value,
            )
        except Exception as e:
            logger.error(f"Error calculating indicators: {e}")
            raise


class GPTAnalyzer:
    """Analyzes indicator values using OpenAI GPT API."""

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4"):
        """
        Initialize GPT analyzer.

        Args:
            api_key: OpenAI API key (uses OPENAI_API_KEY env var if None)
            model: GPT model to use
        """
        if api_key is None and os.environ.get("OPENAI_API_KEY") is None:
            self.client = None
            logger.warning(
                "GPTAnalyzer initialized without an API key; analysis requests will fail until OPENAI_API_KEY is set."
            )
        else:
            self.client = OpenAI(api_key=api_key)
        self.model = model

    def analyze(self, indicators: IndicatorValues) -> GPTAnalysis:
        """
        Analyze indicators using GPT to generate buy/sell signal.

        Args:
            indicators: Calculated indicator values

        Returns:
            GPTAnalysis containing signal, confidence, and reasoning

        Raises:
            Exception: If API call fails
        """
        if self.client is None:
            raise RuntimeError(
                "OpenAI client not initialized. Set OPENAI_API_KEY or provide api_key when creating GPTAnalyzer."
            )

        prompt = self._build_analysis_prompt(indicators)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert forex trading analyst. "
                            "Analyze technical indicators and provide a clear buy/sell signal. "
                            "Always respond with valid JSON."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                response_format={"type": "json_object"},
            )

            result_text = response.choices[0].message.content
            result = json.loads(result_text)

            signal = SignalType[result.get("signal", "HOLD").upper()]
            confidence = float(result.get("confidence", 0.5))
            confidence = max(0.0, min(1.0, confidence))  # Clamp to 0-1

            return GPTAnalysis(
                signal=signal,
                confidence=confidence,
                reasoning=result.get("reasoning", ""),
                key_indicators=result.get("key_indicators", []),
                raw_response=result_text,
            )
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse GPT response as JSON: {e}")
            raise
        except Exception as e:
            logger.error(f"GPT API error: {e}")
            raise

    @staticmethod
    def _build_analysis_prompt(indicators: IndicatorValues) -> str:
        """Build the analysis prompt for GPT."""
        return f"""
Analyze the following technical indicators for a forex trading signal:

Indicator Values:
- EMA (12): {indicators.ema_value:.4f}
- RSI (14): {indicators.rsi_value:.2f}
- MACD Line: {indicators.macd_line:.6f}
- MACD Signal: {indicators.macd_signal:.6f}
- MACD Histogram: {indicators.macd_histogram:.6f}
- Bollinger Bands Upper: {indicators.bb_upper:.4f}
- Bollinger Bands Middle: {indicators.bb_middle:.4f}
- Bollinger Bands Lower: {indicators.bb_lower:.4f}
- Volatility: {indicators.volatility_value:.4f}

Based on these indicators, provide:
1. A trading signal (BUY, SELL, or HOLD)
2. Your confidence level (0.0 to 1.0)
3. Brief reasoning for the signal
4. Which 2-3 indicators were most important in your decision

Respond ONLY with valid JSON in this format:
{{
    "signal": "BUY|SELL|HOLD",
    "confidence": 0.0-1.0,
    "reasoning": "explanation",
    "key_indicators": ["indicator1", "indicator2"]
}}
"""


class ClaudeReviewer:
    """Reviews and validates GPT analysis using Claude API."""

    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-5-sonnet-20241022"):
        """
        Initialize Claude reviewer.

        Args:
            api_key: Anthropic API key (uses ANTHROPIC_API_KEY env var if None)
            model: Claude model to use
        """
        if anthropic is None:
            self.client = None
            logger.warning(
                "Anthropic SDK is not installed; Claude reviewing is disabled. "
                "Install the 'anthropic' package to enable ClaudeReview."
            )
        else:
            self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def review(
        self,
        indicators: IndicatorValues,
        gpt_analysis: GPTAnalysis,
    ) -> ClaudeReview:
        """
        Review GPT analysis using Claude as corrective layer.

        Args:
            indicators: Original indicator values
            gpt_analysis: Initial GPT analysis

        Returns:
            ClaudeReview containing validation, corrections, and final signal

        Raises:
            Exception: If API call fails
        """
        if self.client is None:
            raise RuntimeError(
                "Anthropic client not initialized. Install the anthropic package or provide ANTHROPIC_API_KEY."
            )

        prompt = self._build_review_prompt(indicators, gpt_analysis)

        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
            )

            result_text = message.content[0].text

            # Parse Claude's response - try to extract JSON if present
            review_result = self._parse_claude_response(result_text)

            is_valid = review_result.get("is_valid", True)
            confidence = float(review_result.get("confidence", gpt_analysis.confidence))
            confidence = max(0.0, min(1.0, confidence))  # Clamp to 0-1
            final_signal_str = review_result.get("final_signal", gpt_analysis.signal.value)

            try:
                final_signal = SignalType[final_signal_str.upper()]
            except KeyError:
                final_signal = gpt_analysis.signal

            return ClaudeReview(
                is_valid=is_valid,
                confidence=confidence,
                corrections=review_result.get("corrections", ""),
                final_signal=final_signal,
                risk_assessment=review_result.get("risk_assessment", ""),
                raw_response=result_text,
            )
        except Exception as e:
            logger.error(f"Claude API error: {e}")
            raise

    @staticmethod
    def _build_review_prompt(indicators: IndicatorValues, gpt_analysis: GPTAnalysis) -> str:
        """Build the review prompt for Claude."""
        return f"""
You are a senior forex trading analyst. Review the following technical analysis and GPT recommendation.

INDICATOR VALUES:
- EMA (12): {indicators.ema_value:.4f}
- RSI (14): {indicators.rsi_value:.2f}
- MACD Line: {indicators.macd_line:.6f}
- MACD Signal: {indicators.macd_signal:.6f}
- MACD Histogram: {indicators.macd_histogram:.6f}
- Bollinger Bands - Upper: {indicators.bb_upper:.4f}, Middle: {indicators.bb_middle:.4f}, Lower: {indicators.bb_lower:.4f}
- Volatility: {indicators.volatility_value:.4f}

GPT RECOMMENDATION:
- Signal: {gpt_analysis.signal.value}
- Confidence: {gpt_analysis.confidence:.2f}
- Reasoning: {gpt_analysis.reasoning}
- Key Indicators: {', '.join(gpt_analysis.key_indicators)}

Please review this analysis and:
1. Validate whether the GPT signal is correct based on the indicators
2. Provide your own assessment (confirm, revise, or override the signal)
3. Rate your confidence in the final signal
4. Identify any risks or concerns
5. Explain any corrections needed

Provide your response as JSON:
{{
    "is_valid": true/false,
    "confidence": 0.0-1.0,
    "final_signal": "BUY|SELL|HOLD",
    "corrections": "any adjustments or explanations",
    "risk_assessment": "risk level and considerations"
}}
"""

    @staticmethod
    def _parse_claude_response(response_text: str) -> dict:
        """Parse Claude's response, extracting JSON if present."""
        try:
            # Try to find JSON in the response
            import re
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except (json.JSONDecodeError, AttributeError):
            pass

        # Fallback: return a structured response based on text
        return {
            "is_valid": True,
            "confidence": 0.7,
            "final_signal": "HOLD",
            "corrections": response_text,
            "risk_assessment": "Manual review recommended",
        }


class SignalGenerator:
    """
    Main orchestrator for the complete signal generation pipeline.

    Pipeline:
    1. Calculate indicators from price data
    2. Analyze with GPT
    3. Review with Claude
    4. Return final validated signal
    """

    def __init__(
        self,
        gpt_api_key: Optional[str] = None,
        claude_api_key: Optional[str] = None,
        gpt_model: str = "gpt-4",
        claude_model: str = "claude-3-5-sonnet-20241022",
        **indicator_params,
    ):
        """
        Initialize signal generator with all components.

        Args:
            gpt_api_key: OpenAI API key
            claude_api_key: Anthropic API key
            gpt_model: GPT model to use
            claude_model: Claude model to use
            **indicator_params: Additional parameters for IndicatorCalculator
        """
        self.gpt_api_key = gpt_api_key
        self.gpt_model = gpt_model
        self.calculator = IndicatorCalculator(**indicator_params)
        self.gpt_analyzer = GPTAnalyzer(api_key=gpt_api_key, model=gpt_model)
        self.claude_reviewer = ClaudeReviewer(api_key=claude_api_key, model=claude_model)
        self.loss_researcher = None
        self.loss_audit_path = None

    def generate_signal(self, prices: pd.Series) -> FinalSignal:
        """
        Generate final trading signal through complete pipeline.

        Pipeline:
        1. Calculate indicators
        2. Get GPT analysis
        3. Get Claude review
        4. Combine results

        Args:
            prices: Series of price data

        Returns:
            FinalSignal with complete analysis chain

        Raises:
            ValueError: If price data is invalid
            Exception: If API calls fail
        """
        logger.info("Starting signal generation pipeline")

        # Step 1: Calculate indicators
        logger.debug("Step 1: Calculating indicators")
        indicators = self.calculator.calculate(prices)

        # Step 2: GPT analysis
        logger.debug("Step 2: GPT analysis")
        gpt_analysis = self.gpt_analyzer.analyze(indicators)
        logger.info(f"GPT Signal: {gpt_analysis.signal.value} (confidence: {gpt_analysis.confidence:.2f})")

        # Step 3: Claude review
        logger.debug("Step 3: Claude review")
        claude_review = self.claude_reviewer.review(indicators, gpt_analysis)
        logger.info(f"Claude Signal: {claude_review.final_signal.value} (confidence: {claude_review.confidence:.2f})")

        # Step 4: Combine results
        final_signal = self._combine_signals(
            gpt_analysis,
            claude_review,
            indicators,
        )

        logger.info(
            f"Final Signal: {final_signal.signal.value} (confidence: {final_signal.confidence:.2f})"
        )

        return final_signal

    @staticmethod
    def _combine_signals(
        gpt_analysis: GPTAnalysis,
        claude_review: ClaudeReview,
        indicators: IndicatorValues,
    ) -> FinalSignal:
        """
        Combine GPT and Claude results into final signal.

        Strategy:
        - If Claude confirms GPT: use Claude signal with high confidence
        - If Claude differs: use Claude signal (reviewer has final say)
        - Average confidences with higher weight to Claude

        Args:
            gpt_analysis: Initial GPT analysis
            claude_review: Claude review results
            indicators: Original indicator values

        Returns:
            FinalSignal combining both analyses
        """
        # Claude has the final say as the review/corrective layer
        final_signal = claude_review.final_signal
        
        # Weight confidence: 40% GPT, 60% Claude (Claude is reviewer)
        combined_confidence = (
            gpt_analysis.confidence * 0.4 + claude_review.confidence * 0.6
        )

        return FinalSignal(
            signal=final_signal,
            confidence=combined_confidence,
            gpt_signal=gpt_analysis.signal,
            claude_signal=claude_review.final_signal,
            gpt_confidence=gpt_analysis.confidence,
            claude_confidence=claude_review.confidence,
            indicators=indicators,
            gpt_analysis=gpt_analysis.reasoning,
            claude_review=claude_review.corrections,
        )

    def _ensure_loss_researcher(self) -> None:
        """Lazily initialize loss researcher to avoid import cycles."""
        if self.loss_researcher is None:
            from bot.strategy.learning import LossResearcher

            self.loss_researcher = LossResearcher(
                api_key=self.gpt_api_key,
                model=self.gpt_model,
            )

    def process_trade_result(
        self,
        entry_price: float,
        exit_price: float,
        pnl: float,
        final_signal: FinalSignal,
        trade_metadata: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Process trade result and trigger auto-research when the trade loses."""
        if pnl >= 0:
            logger.info("Trade closed without loss: pnl=%s", pnl)
            return None

        self._ensure_loss_researcher()
        assert self.loss_researcher is not None

        from bot.strategy.learning import LossAnalysis, TradeLossEntry

        loss_entry = TradeLossEntry(
            timestamp=datetime.now(tz=timezone.utc).isoformat(),
            entry_price=entry_price,
            exit_price=exit_price,
            pnl=pnl,
            signal=final_signal.signal,
            confidence=final_signal.confidence,
            indicators=final_signal.indicators.to_dict(),
            indicator_parameters={
                "ema_period": self.calculator.ema_period,
                "rsi_period": self.calculator.rsi_period,
                "macd_fast": self.calculator.macd_fast,
                "macd_slow": self.calculator.macd_slow,
                "macd_signal": self.calculator.macd_signal,
                "bb_period": self.calculator.bb_period,
                "bb_std": self.calculator.bb_std,
                "volatility_period": self.calculator.volatility_period,
            },
            trade_metadata=trade_metadata or {},
        )

        analysis = self.loss_researcher.analyze_loss(loss_entry)

        if analysis.suggested_parameter_updates:
            self.calculator.update_params(**analysis.suggested_parameter_updates)
            logger.info(
                "Auto-updated indicator parameters from loss research: %s",
                analysis.suggested_parameter_updates,
            )
        else:
            logger.info("Loss research completed without parameter updates.")

        return analysis.to_dict()


# ============================================================================
# Example usage
# ============================================================================

if __name__ == "__main__":
    import sys

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Example: Generate signal from sample data
    try:
        # Generate sample price data
        np.random.seed(42)
        price_data = pd.Series(
            100 + np.cumsum(np.random.randn(100) * 0.5),
            name="price",
        )

        # Initialize generator
        generator = SignalGenerator()

        # Generate signal
        signal = generator.generate_signal(price_data)

        # Display results
        print("\n" + "=" * 60)
        print("FINAL TRADING SIGNAL")
        print("=" * 60)
        print(f"Signal: {signal.signal.value}")
        print(f"Confidence: {signal.confidence:.2f}")
        print(f"\nGPT Analysis:")
        print(f"  Signal: {signal.gpt_signal.value} (confidence: {signal.gpt_confidence:.2f})")
        print(f"  Analysis: {signal.gpt_analysis}")
        print(f"\nClaude Review:")
        print(f"  Final Signal: {signal.claude_signal.value} (confidence: {signal.claude_confidence:.2f})")
        print(f"  Review: {signal.claude_review}")
        print(f"\nIndicators:")
        for key, value in signal.indicators.to_dict().items():
            if key != "timestamp":
                print(f"  {key}: {value}")
        print("=" * 60)

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
