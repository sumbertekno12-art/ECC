# Signal Generator System Architecture

## Overview

Signal Generator adalah sistem multi-tahap untuk menghasilkan sinyal trading forex yang validated. Sistem ini menggabungkan analisa teknis dengan dua AI layer (GPT + Claude) untuk memberikan sinyal yang lebih akurat dan terpercaya.

```
┌─────────────────────────────────────────────────────────────────┐
│                      SIGNAL GENERATION PIPELINE                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  [Price Data]                                                   │
│       ↓                                                          │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ 1. INDICATOR CALCULATION                                │  │
│  │    • EMA (12)           • Bollinger Bands (20)          │  │
│  │    • RSI (14)           • Volatility (14)               │  │
│  │    • MACD (12/26/9)                                     │  │
│  └──────────────────────────────────────────────────────────┘  │
│       ↓                                                          │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ 2. GPT ANALYSIS (Initial Signal)                        │  │
│  │    • Analyzes 9 indicator values                        │  │
│  │    • Returns: Signal (BUY/SELL/HOLD)                   │  │
│  │    • Returns: Confidence (0.0-1.0)                     │  │
│  │    • Returns: Reasoning & key indicators               │  │
│  └──────────────────────────────────────────────────────────┘  │
│       ↓                                                          │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ 3. CLAUDE REVIEW (Validation Layer)                     │  │
│  │    • Reviews GPT analysis against indicators            │  │
│  │    • Can confirm, revise, or override signal           │  │
│  │    • Provides risk assessment                          │  │
│  │    • Has final say (corrective layer)                  │  │
│  └──────────────────────────────────────────────────────────┘  │
│       ↓                                                          │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ 4. FINAL SIGNAL GENERATION                              │  │
│  │    • Combines GPT + Claude confidence                  │  │
│  │    • Uses Claude signal (as reviewer)                  │  │
│  │    • Returns FinalSignal with metadata                 │  │
│  └──────────────────────────────────────────────────────────┘  │
│       ↓                                                          │
│  [Final Signal + Confidence + Analysis]                         │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Architecture Components

### 1. IndicatorCalculator
**Tanggung Jawab**: Menghitung 5 indikator teknis utama

```python
calculator = IndicatorCalculator(
    ema_period=12,
    rsi_period=14,
    macd_fast=12,
    macd_slow=26,
    macd_signal=9,
    bb_period=20,
    bb_std=2.0,
    volatility_period=14
)

indicators = calculator.calculate(prices)
# Returns: IndicatorValues dengan 9 nilai indikator
```

**Output**: `IndicatorValues` dataclass dengan:
- `ema_value`: Exponential Moving Average
- `rsi_value`: Relative Strength Index (0-100)
- `macd_line`, `macd_signal`, `macd_histogram`: MACD components
- `bb_upper`, `bb_middle`, `bb_lower`: Bollinger Bands levels
- `volatility_value`: Annualized volatility

### 2. GPTAnalyzer
**Tanggung Jawab**: Analisa indikator menggunakan OpenAI GPT API

```python
gpt = GPTAnalyzer(api_key="your-openai-key", model="gpt-4")
gpt_analysis = gpt.analyze(indicators)
# Returns: GPTAnalysis dengan signal, confidence, reasoning
```

**Output**: `GPTAnalysis` dataclass dengan:
- `signal`: SignalType.BUY | SELL | HOLD
- `confidence`: Float 0.0-1.0
- `reasoning`: String penjelasan analisis
- `key_indicators`: List indikator terpenting
- `raw_response`: Raw JSON response dari GPT

### 3. ClaudeReviewer
**Tanggung Jawab**: Review dan validasi analisis GPT sebagai quality control layer

```python
claude = ClaudeReviewer(api_key="your-anthropic-key", model="claude-3-5-sonnet-20241022")
claude_review = claude.review(indicators, gpt_analysis)
# Returns: ClaudeReview dengan final signal after validation
```

**Output**: `ClaudeReview` dataclass dengan:
- `is_valid`: Boolean validasi
- `confidence`: Float 0.0-1.0
- `final_signal`: Signal akhir (dapat berbeda dari GPT)
- `corrections`: String penjelasan perbedaan/koreksi
- `risk_assessment`: Evaluasi risiko
- `raw_response`: Raw response dari Claude

### 4. SignalGenerator (Orchestrator)
**Tanggung Jawab**: Mengelola seluruh pipeline

```python
generator = SignalGenerator(
    gpt_api_key="your-openai-key",
    claude_api_key="your-anthropic-key",
    gpt_model="gpt-4",
    claude_model="claude-3-5-sonnet-20241022"
)

final_signal = generator.generate_signal(prices)
# Returns: FinalSignal dengan semua data lengkap
```

**Output**: `FinalSignal` dataclass dengan:
- `signal`: Final trading signal
- `confidence`: Combined confidence (40% GPT + 60% Claude)
- `gpt_signal`: Original GPT signal
- `claude_signal`: Claude final signal
- `gpt_confidence`: GPT confidence level
- `claude_confidence`: Claude confidence level
- `indicators`: IndicatorValues
- `gpt_analysis`: GPT reasoning
- `claude_review`: Claude review/corrections

## Usage Examples

### Basic Usage

```python
import pandas as pd
from bot.strategy import SignalGenerator

# Load price data
prices = pd.read_csv("price_data.csv")["close"]

# Initialize generator
generator = SignalGenerator(
    gpt_api_key="sk-...",
    claude_api_key="sk-ant-..."
)

# Generate signal
signal = generator.generate_signal(prices)

# Access results
print(f"Signal: {signal.signal.value}")
print(f"Confidence: {signal.confidence:.2f}")
print(f"GPT Analysis: {signal.gpt_analysis}")
print(f"Claude Review: {signal.claude_review}")
```

### Custom Indicator Parameters

```python
generator = SignalGenerator(
    gpt_api_key="sk-...",
    claude_api_key="sk-ant-...",
    # Custom indicator parameters
    ema_period=20,
    rsi_period=21,
    bb_period=25,
    volatility_period=20
)
```

### Accessing Individual Components

```python
from bot.strategy import (
    IndicatorCalculator,
    GPTAnalyzer,
    ClaudeReviewer
)

# Step 1: Calculate indicators
calc = IndicatorCalculator()
indicators = calc.calculate(prices)

# Step 2: GPT Analysis
gpt = GPTAnalyzer(api_key="sk-...")
gpt_result = gpt.analyze(indicators)

# Step 3: Claude Review
claude = ClaudeReviewer(api_key="sk-ant-...")
claude_result = claude.review(indicators, gpt_result)

# Or use complete pipeline
generator = SignalGenerator(...)
final = generator.generate_signal(prices)
```

## Signal Types

```python
from bot.strategy import SignalType

SignalType.BUY    # Strong buy signal
SignalType.SELL   # Strong sell signal
SignalType.HOLD   # No clear signal, maintain position
SignalType.NEUTRAL # Neutral outlook
```

## Data Flow & Processing

### 1. Indicator Calculation (IndicatorCalculator)
```
Price Series → EMA, RSI, MACD, BB, Volatility → IndicatorValues
```

Input: `pd.Series` of prices  
Output: `IndicatorValues` (9 metrics)  
Error Handling: ValueError jika price series terlalu pendek

### 2. GPT Analysis (GPTAnalyzer)
```
IndicatorValues → GPT API Call → JSON Parsing → GPTAnalysis
```

Input: `IndicatorValues`  
Output: `GPTAnalysis` (signal + confidence + reasoning)  
API: OpenAI GPT-4 (default)  
Response Format: JSON

### 3. Claude Review (ClaudeReviewer)
```
IndicatorValues + GPTAnalysis → Claude API → Review Response → ClaudeReview
```

Input: `IndicatorValues`, `GPTAnalysis`  
Output: `ClaudeReview` (validation + final signal)  
API: Anthropic Claude 3.5 Sonnet (default)  
Response Format: JSON (with fallback parsing)

### 4. Signal Combination (SignalGenerator)
```
GPTAnalysis + ClaudeReview → Confidence Weighting (40%/60%) → FinalSignal
```

Confidence Weighting:
- GPT: 40% weight (initial analyzer)
- Claude: 60% weight (review/validation layer)

Signal Priority:
- Claude signal takes precedence (as corrective layer)
- If signals differ, Claude's signal is final decision

## Confidence Scoring

### GPT Confidence
- Based on indicator alignment
- Higher when multiple indicators agree
- Range: 0.0 (very uncertain) to 1.0 (very confident)

### Claude Confidence
- Based on validation of GPT analysis
- Can be lower if GPT's reasoning is flawed
- Range: 0.0 (very uncertain) to 1.0 (very confident)

### Final Confidence
```
Final Confidence = (GPT Conf × 0.4) + (Claude Conf × 0.6)
```

## Error Handling

### IndicatorCalculator
- `ValueError`: Price series terlalu pendek untuk perhitungan
- `Exception`: Generic error selama kalkulasi indikator

### GPTAnalyzer
- `json.JSONDecodeError`: GPT response tidak valid JSON
- `Exception`: OpenAI API error

### ClaudeReviewer
- Graceful fallback: Jika parsing gagal, gunakan default response
- `Exception`: Anthropic API error

### SignalGenerator
- Logs setiap step (INFO level)
- Propagates exceptions dari components
- Debug logs untuk detailed tracing

## Logging

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

# Log levels:
# DEBUG: Detailed component steps
# INFO: Pipeline milestones, signal decisions
# WARNING: Potential issues
# ERROR: Failures dalam API calls atau calculations
```

## Performance Considerations

1. **Indicator Calculation**: O(n) where n = price series length
2. **GPT API Call**: ~2-5 seconds (network dependent)
3. **Claude API Call**: ~2-5 seconds (network dependent)
4. **Total Pipeline**: ~5-15 seconds per signal generation

## Requirements

```
pandas>=1.3.0
numpy>=1.21.0
openai>=1.0.0
anthropic>=0.4.0
```

## Testing

```python
# Unit test example
import pandas as pd
import numpy as np

prices = pd.Series(100 + np.cumsum(np.random.randn(100) * 0.5))
generator = SignalGenerator()
signal = generator.generate_signal(prices)

assert signal.signal in [SignalType.BUY, SignalType.SELL, SignalType.HOLD]
assert 0.0 <= signal.confidence <= 1.0
assert len(signal.gpt_analysis) > 0
assert len(signal.claude_review) > 0
```

## Future Enhancements

1. **Caching**: Cache indicator calculations untuk same price data
2. **Backtesting**: Integration dengan backtest engine
3. **Risk Management**: Position sizing berdasarkan confidence
4. **Multiple Timeframes**: Analisis pada berbagai timeframe
5. **Ensemble Methods**: Weight multiple models/approaches
6. **Learning**: Track signal accuracy over time
7. **Webhooks**: Send signals ke execution engine otomatis
