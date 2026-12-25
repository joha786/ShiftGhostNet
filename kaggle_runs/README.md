# Executed Kaggle notebooks (2x Tesla T4)

All 194 training runs of the paper were trained in these three Kaggle sessions, in this order:

| Notebook | What it trained | Runs |
|---|---|---|
| 1_gsnet-v3_original_111_runs.ipynb | original baselines, model family and ablation (seeds 0-2) | 111 |
| 2_gsnet-v4_session1_75_runs.ipynb | added baselines, extra seeds 3-4, learning-rate check, most of the 100-epoch check | 75 |
| 3_gsnet-v4-1_session2_8_runs_and_report.ipynb | last 100-epoch run, the 7 ImageNet-64 runs, latency, all tables and figures | 8 |

Each session imports the finished runs of the previous one and trains only what is missing.
"GSNet" is the earlier name of ShiftGhostNet.
