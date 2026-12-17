# Open-Source SOTA vs T-SUM System & Deployment Comparison

| model | hd_map_required | min_obs_s | nn_params | gbdt_models | gpu_ms_scene_b1 | gpu_ms_scene_b32 | e2e_ms_scene_b1 | main_event_coverage_pct | all_event_coverage_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SIMPL (HD-Map, 1 ckpt) | Yes | 5.0000 | 2646481 | 0 | 7.7540 | 6.1740 | 35.0480 | 90.0500 | 63.7000 |
| SIMPL (No-Map, 1 ckpt) | No (ablation) | 5.0000 | 2646481 | 0 | 3.6490 | 1.5310 | 25.4270 | 90.0500 | 63.7000 |
| E2 (1-seed, No-Map) | No | 2.0000 | 1833084 | 0 | 0.9640 | 0.3170 | 1.9640 | 100.0000 | 100.0000 |
| M5-v2 (Past-Only LGBM, CPU-only) | No | 2.0000 | 0 | 3 | 0.0000 | 0.0000 | 14.4500 | 100.0000 | 100.0000 |
| M6-v2 (Deployed: 3xE2 + 9xM6-A + 3xLGBM) | No | 2.0000 | 5848317 | 3 | 3.3910 | 1.0510 | 17.9150 | 100.0000 | 100.0000 |

> Argoverse 2.0 데이터 © 2021 Argo AI, LLC, CC BY-NC-SA 4.0
