# Arsitektur Forex Trading Bot

Dokumen ini mencatat desain komponen dan aliran data untuk bot trading Forex demo Exness.

- `data` — pipeline data historis dan streaming, normalisasi, dan buffer time-series.
- `indicators` — perhitungan EMA, BB, RSI, MACD, dan volatility.
- `strategy` — logika entry/exit, filter sinyal, manajemen risiko, dan penentuan ukuran posisi.
- `execution` — adapter broker Exness demo, simulasi order, dan manajemen order lifecycle.
- `evaluation` — metrik performa, log trade, dan analisis loss.
- `auto_research` — loop penelitian otomatis yang mengekstrak akar penyebab loss dan mengusulkan perbaikan.
