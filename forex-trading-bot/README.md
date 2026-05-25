# Forex Trading Bot for Demo Exness

## Tujuan
Proyek ini merancang bot trading Forex untuk akun demo Exness dengan tujuan riset dan validasi. Fokus utama adalah membangun arsitektur sistem yang menggunakan 5 indikator teknikal: EMA, Bollinger Bands (BB), RSI, MACD, dan volatilitas.

Target win rate 80% dijadikan sasaran penelitian dan optimasi, bukan jaminan otomatis. Implementasi awal akan memprioritaskan desain, backtest, dan auto-research yang mempelajari loss.

## Ringkasan Arsitektur

Bot ini akan dibangun sebagai aplikasi Python modular yang terdiri dari lima domain utama:

1. `data` — Mendapatkan dan menormalisasi data historis dan real-time dari Exness demo atau sumber data terpisah.
2. `indicators` — Menghitung sinyal teknikal:
   - EMA (Exponential Moving Average)
   - BB (Bollinger Bands)
   - RSI (Relative Strength Index)
   - MACD (Moving Average Convergence Divergence)
   - Volatility (misalnya ATR atau standar deviasi harga)
3. `strategy` — Menggabungkan sinyal indikator, menetapkan aturan entry/exit, dan mengelola posisi serta risiko.
4. `execution` — Adapter broker untuk demo Exness dan logika order execution.
5. `evaluation` — Metrik performa, analisis loss, dan mekanisme auto-research untuk perbaikan algoritma.

## Sistem Evaluasi Otomatis (Auto-Research)

Tujuan auto-research adalah membuat loop pembelajaran berkelanjutan:

- Rekam setiap trade, termasuk kondisi indikator saat entry dan exit.
- Klasifikasikan hasil sebagai profit atau loss.
- Analisis kasus loss untuk mencari pola penyebab, misalnya:
  - sinyal bertentangan antara EMA dan MACD
  - harga menembus Bollinger Band dengan momentum rendah
  - RSI mendekati level overbought/oversold saat sinyal entry
  - volatilitas terlalu rendah atau terlalu tinggi
- Hasilkan rekomendasi perbaikan parameter atau aturan strategi.
- Simulasikan ulang perubahan menggunakan backtester untuk mengevaluasi dampaknya.

## Struktur Folder

```
forex-trading-bot/
  README.md
  pyproject.toml
  src/
    bot/
      data/
      indicators/
      strategy/
      execution/
      evaluation/
      backtest/
      utils/
  tests/
    unit/
    integration/
  docs/
    architecture.md
    evaluation.md
  scripts/
    run_demo.py
    run_backtest.py
    run_research.py
```

## Langkah Kerja Awal

1. Rancang konvensi data dan format input untuk Exness demo.
2. Implementasikan modul indikator teknikal dan unit test dasar.
3. Buat engine strategi yang menggabungkan sinyal EMA, BB, RSI, MACD, dan volatilitas.
4. Hubungkan adapter demo Exness untuk simulasi order.
5. Bangun modul evaluasi dan auto-research untuk analisis loss dan iterasi parameter.

## Catatan Penting

- Akun demo Exness digunakan untuk validasi dan eksperimen; jangan gunakan eksekusi real untuk tahap awal.
- Target 80% win rate akan dicapai melalui eksperimen, backtest, dan perbaikan berulang.
- Sistem auto-research dirancang untuk memperbaiki algoritma secara konsisten, bukan hanya menyesuaikan parameter secara manual.
