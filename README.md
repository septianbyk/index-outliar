# gap-model

Stat-arb gap perp index terhadap komponennya, dengan filter rezim Markov-switching AR(1).
Hanya membaca data Vega (`~/vega/futures/data` atau `--data`).

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python gap.py --hours 6 --train-days 30

- Rezim dilatih pada close 1 menit Binance sebelum periode uji, disimpan di `hist/`.
- Probabilitas rezim memakai filter maju dari bar yang sudah tutup.
- Funding dihitung. Market impact, antrean, partial fill, dan margin belum.
- Bobot komponen dianggap tetap selama history.
