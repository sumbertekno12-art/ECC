import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))

from bot.strategy import SignalGenerator, SignalType
from bot.strategy.signal_generator import FinalSignal, IndicatorValues


def test_indicator_calculator_update_params():
    generator = SignalGenerator()
    generator.calculator.update_params(ema_period=15, bb_std=2.5, unknown_param=100)

    assert generator.calculator.ema_period == 15
    assert generator.calculator.bb_std == 2.5


def test_process_trade_result_triggers_auto_research(monkeypatch):
    import bot.strategy.learning as learning_module

    class FakeResearcher:
        def __init__(self, api_key=None, model=None):
            pass

        def analyze_loss(self, entry):
            class FakeAnalysis:
                suggested_parameter_updates = {"ema_period": 18, "bb_std": 2.2}

                def to_dict(self):
                    return {
                        "root_cause": "Signal entered too early while volatility was rising.",
                        "suggested_parameter_updates": self.suggested_parameter_updates,
                        "parameter_explanation": "Increase smoothing and widen Bollinger band range.",
                        "recommended_action": "Use higher confidence signals after volatility cools.",
                    }

            return FakeAnalysis()

    monkeypatch.setattr(learning_module, "LossResearcher", FakeResearcher)

    generator = SignalGenerator()
    indicators = IndicatorValues(
        ema_value=100.0,
        rsi_value=55.0,
        macd_line=0.1,
        macd_signal=0.05,
        macd_histogram=0.05,
        bb_upper=101.0,
        bb_middle=100.0,
        bb_lower=99.0,
        volatility_value=0.02,
    )
    final_signal = FinalSignal(
        signal=SignalType.BUY,
        confidence=0.45,
        gpt_signal=SignalType.BUY,
        claude_signal=SignalType.BUY,
        gpt_confidence=0.45,
        claude_confidence=0.45,
        indicators=indicators,
        gpt_analysis="Test GPT analysis.",
        claude_review="Test Claude review.",
    )

    analysis = generator.process_trade_result(
        entry_price=100.0,
        exit_price=98.0,
        pnl=-2.0,
        final_signal=final_signal,
        trade_metadata={"market": "EURUSD"},
    )

    assert generator.calculator.ema_period == 18
    assert generator.calculator.bb_std == 2.2
    assert analysis["root_cause"] == "Signal entered too early while volatility was rising."
