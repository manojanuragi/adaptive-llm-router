# Savings benchmark history

Each row is one run of `benchmarks/record_savings.py`: everyday tasks sent through
the router, and straight to Sonnet for comparison. Daily runs use 2 or 3 new tasks
each time, so one row says little; look at several together. Costs are at API
prices. Every model answer is in `savings_history.jsonl`.

| Run (UTC) | Tasks | Tool | Local | Haiku | Sonnet | Router correct | Same tasks: router / Sonnet correct | Router cost | Sonnet cost | Saved |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-08 04:25 | 40 | 7 | 3 | 26 | 4 | 39/40 | 34/35 / 35/35 | $0.0896 | $0.3173 | 71.8% |
| 2026-12-08 06:48 | 3 | 1 | 0 | 1 | 1 | 3/3 | 2/2 / 2/2 | $0.0132 | $0.0220 | 39.8% |
| 2026-12-08 06:51 | 2 | 0 | 1 | 1 | 0 | 1/2 | 1/2 / 2/2 | $0.0003 | $0.0068 | 95.3% |
| 2026-12-09 15:15 | 3 | 1 | 0 | 1 | 1 | 3/3 | 3/3 / 3/3 | $0.0286 | $0.0386 | 25.8% |
| 2026-12-10 17:08 | 2 | 0 | 0 | 2 | 0 | 2/2 | 2/2 / 2/2 | $0.0005 | $0.0051 | 89.5% |
| 2026-12-11 18:32 | 3 | 1 | 0 | 1 | 1 | 3/3 | 2/2 / 2/2 | $0.0114 | $0.0124 | 8.7% |
| 2026-12-12 17:10 | 2 | 0 | 1 | 1 | 0 | 1/2 | 1/1 / 1/1 | $0.0002 | $0.0027 | 94.2% |
| 2026-12-13 16:25 | 3 | 1 | 0 | 1 | 1 | 3/3 | 3/3 / 3/3 | $0.0147 | $0.0176 | 16.5% |
| 2026-12-14 17:51 | 2 | 0 | 1 | 1 | 0 | 2/2 | 1/1 / 1/1 | $0.0004 | $0.0086 | 95.2% |
| 2026-12-15 21:59 | 3 | 1 | 0 | 1 | 1 | 3/3 | 2/2 / 2/2 | $0.0083 | $0.0127 | 34.9% |
| 2026-12-16 13:40 | 2 | 0 | 0 | 2 | 0 | 2/2 | 2/2 / 2/2 | $0.0007 | $0.0114 | 94.2% |
| 2026-12-17 08:43 | 3 | 1 | 0 | 1 | 1 | 3/3 | 3/3 / 3/3 | $0.0100 | $0.0138 | 27.9% |
