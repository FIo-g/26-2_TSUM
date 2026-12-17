"""Unit and mock E2E tests for SIMPL AV2 SOTA pure-PyTorch adapter and benchmark evaluator."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from tsum.schema import AV2_ATTRIBUTION, make_mock_workspace


class _FakeLaneNet(nn.Module):
    def __init__(self, in_size: int = 16, d: int = 16) -> None:
        super().__init__()
        self.fc = nn.Linear(in_size, d)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        if feats.shape[0] == 0:
            raise RuntimeError("LaneNet crashes on empty 0-lane tensor")
        out = self.fc(feats).max(dim=1).values
        # Reproduce SIMPL PointAggregateBlock .squeeze() bug when N_lane == 1
        return out.squeeze()


class _FakeFuseScene(nn.Module):
    def forward(self, tokens: torch.Tensor, rpe: torch.Tensor, mask: torch.Tensor | None) -> tuple[torch.Tensor, None]:
        assert tokens.ndim == 2
        assert rpe.shape[0] == tokens.shape[0] and rpe.shape[1] == tokens.shape[0]
        return tokens + rpe.mean(dim=1), None


class _FakeFusionNet(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.proj_actor = nn.Linear(d, d)
        self.proj_lane = nn.Linear(d, d)
        self.proj_rpe_scene = nn.Linear(5, d)
        self.fuse_scene = _FakeFuseScene()


class _FakePredNet(nn.Module):
    def __init__(self, d: int = 16, num_modes: int = 6, pred_len: int = 60) -> None:
        super().__init__()
        self.num_modes = num_modes
        self.pred_len = pred_len
        self.cls_head = nn.Linear(d, num_modes)
        self.reg_head = nn.Linear(d, num_modes * pred_len * 2)

    def forward(self, actors: torch.Tensor, actor_idcs: list[torch.Tensor]):
        cls_all = torch.softmax(self.cls_head(actors), dim=-1)
        reg_all = self.reg_head(actors).view(-1, self.num_modes, self.pred_len, 2)
        res_cls = [cls_all[idx] for idx in actor_idcs]
        res_reg = [reg_all[idx] for idx in actor_idcs]
        return res_cls, res_reg, []


class _FakeSimpl(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.actor_net = nn.Sequential(nn.Conv1d(14, d, kernel_size=3, padding=1), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.lane_net = _FakeLaneNet(16, d)
        self.fusion_net = _FakeFusionNet(d)
        self.pred_net = _FakePredNet(d, num_modes=6, pred_len=60)


def test_coordinate_inverse_roundtrip_and_stopped_av_heading():
    from tsum.sota.simpl_adapter import (
        invert_actor_trajs_to_city,
        project_city_to_causal_av_ego_frame,
    )

    rng = np.random.default_rng(123)
    orig_seq = np.array([123.4, -56.7], dtype=np.float64)
    theta_seq = 0.73
    rot_seq = np.array([
        [np.cos(theta_seq), -np.sin(theta_seq)],
        [np.sin(theta_seq), np.cos(theta_seq)],
    ], dtype=np.float64)

    n_actors, k_modes, pred_len = 4, 6, 30
    city_gt = rng.normal(100.0, 20.0, size=(n_actors, k_modes, pred_len, 2))
    trajs_ctrs = rng.normal(0.0, 10.0, size=(n_actors, 2))
    thetas_act = rng.uniform(-np.pi, np.pi, size=(n_actors,))
    trajs_vecs = np.stack([np.cos(thetas_act), np.sin(thetas_act)], axis=-1)

    # Forward city -> scene -> actor
    reg_actor = np.zeros_like(city_gt)
    for i in range(n_actors):
        p_scene = (city_gt[i] - orig_seq) @ rot_seq
        vx, vy = trajs_vecs[i]
        rot_act = np.array([[vx, -vy], [vy, vx]], dtype=np.float64)
        reg_actor[i] = (p_scene - trajs_ctrs[i]) @ rot_act

    rec_city = invert_actor_trajs_to_city(reg_actor, trajs_ctrs, trajs_vecs, orig_seq, rot_seq)
    np.testing.assert_allclose(rec_city, city_gt, atol=1e-4)

    # Causal AV ego-frame projection: moving AV along +x at 10 m/s
    t = np.arange(1, 31, dtype=np.float64) * 0.1
    av_moving = np.column_stack([10.0 * t, np.zeros_like(t)])
    tgt_city = np.column_stack([10.0 * t + 15.0, np.full_like(t, 2.5)])
    ego_proj = project_city_to_causal_av_ego_frame(tgt_city, av_moving, np.array([0.0, 0.0]), 0.0)
    np.testing.assert_allclose(ego_proj[:, 0], 15.0, atol=1e-4)
    np.testing.assert_allclose(ego_proj[:, 1], 2.5, atol=1e-4)

    # Stopped AV (speed < 0.5 m/s) retains av_tc_heading without NaN
    av_stopped = np.tile(np.array([[5.0, 5.0]]), (30, 1))
    h_tc = np.pi / 2.0  # facing +y
    tgt_ahead = np.tile(np.array([[5.0, 15.0]]), (30, 1))  # 10m straight ahead of AV facing +y
    stopped_proj = project_city_to_causal_av_ego_frame(tgt_ahead, av_stopped, np.array([5.0, 5.0]), h_tc)
    assert np.isfinite(stopped_proj).all()
    np.testing.assert_allclose(stopped_proj[:, 0], 10.0, atol=1e-4)
    np.testing.assert_allclose(stopped_proj[:, 1], 0.0, atol=1e-4)


def test_preprocess_preserves_required_roi_tracks_and_lane_graph_shape(tmp_path):
    from tsum.sota.simpl_adapter import preprocess_av2_scenario_for_simpl

    ws = make_mock_workspace(tmp_path, n_seqs=2)
    seq_id = ws["cutin_seq_id"]
    scen_dir = ws["av2_val"] / seq_id

    sample_map = preprocess_av2_scenario_for_simpl(
        scen_dir, seq_id, tc=49, required_track_ids={"cutin_veh"}, include_map=True
    )
    n_a = len(sample_map["trajs_tid"])
    assert "AV" in sample_map["trajs_tid"]
    assert "cutin_veh" in sample_map["trajs_tid"]
    assert sample_map["actors"].shape == (n_a, 14, 48)
    assert sample_map["lanes"].ndim == 3 and sample_map["lanes"].shape[1:] == (10, 16)
    n_l = sample_map["lanes"].shape[0]
    assert n_l > 0
    assert sample_map["rpe_scene"].shape == (5, n_a + n_l, n_a + n_l)
    assert np.isfinite(sample_map["actors"]).all()
    assert np.isfinite(sample_map["lanes"]).all()

    sample_nomap = preprocess_av2_scenario_for_simpl(
        scen_dir, seq_id, tc=49, required_track_ids={"cutin_veh"}, include_map=False
    )
    assert sample_nomap["lanes"].shape == (0, 10, 16)
    assert sample_nomap["rpe_scene"].shape == (5, n_a, n_a)


def test_simpl_forward_flexible_handles_nomap_zero_lanes_and_single_lane():
    from tsum.sota.simpl_adapter import collate_simpl_samples, simpl_forward_flexible

    model = _FakeSimpl(d=16).eval()

    def _mk_sample(n_a: int, n_l: int) -> dict:
        return {
            "actors": np.zeros((n_a, 14, 48), dtype=np.float32),
            "lanes": np.zeros((n_l, 10, 16), dtype=np.float32),
            "rpe_scene": np.zeros((5, n_a + n_l, n_a + n_l), dtype=np.float32),
        }

    # Multi-lane HD-Map
    b_multi = collate_simpl_samples([_mk_sample(3, 4), _mk_sample(2, 2)])
    cls_m, reg_m = simpl_forward_flexible(model, b_multi, no_map=False)
    assert cls_m[0].shape == (3, 6) and reg_m[0].shape == (3, 6, 60, 2)

    # Single-lane squeeze edge case (N_lane == 1)
    b_one = collate_simpl_samples([_mk_sample(2, 1)])
    cls_1, reg_1 = simpl_forward_flexible(model, b_one, no_map=False)
    assert cls_1[0].shape == (2, 6) and reg_1[0].shape == (2, 6, 60, 2)

    # No-Map 0-lane ablation (must bypass lane_net cleanly!)
    b_zero = collate_simpl_samples([_mk_sample(3, 0), _mk_sample(2, 0)])
    cls_0, reg_0 = simpl_forward_flexible(model, b_zero, no_map=True)
    assert cls_0[0].shape == (3, 6) and reg_0[0].shape == (3, 6, 60, 2)
    assert torch.isfinite(reg_0[0]).all()


def test_evaluate_simpl_benchmark_mock_e2e_generates_tables_and_figure(tmp_path):
    from tsum.sota.simpl_adapter import (
        collate_simpl_samples,
        evaluate_simpl_benchmark,
        preprocess_av2_scenario_for_simpl,
        run_simpl_inference_with_model,
    )

    ws = make_mock_workspace(tmp_path, n_seqs=2)
    val_shard = ws["cache_root"] / "val"
    seq_df = pd.read_parquet(val_shard / "seq_ids.parquet")
    trk_df = pd.read_parquet(val_shard / "track_ids.parquet")
    rel_xy = np.load(val_shard / "rel_xy.npy", mmap_mode="r")
    valid = np.load(val_shard / "valid.npy", mmap_mode="r")
    agent_meta = np.load(val_shard / "agent_meta.npy", mmap_mode="r")

    # Build synthetic alarm_val index + E2/CV predictions
    from tsum.models.m4_rule import _build_non_frag_alarm_index
    r, t0, s = _build_non_frag_alarm_index(rel_xy, valid, agent_meta)
    alarm_val_dir = tmp_path / "alarm_val"
    alarm_val_dir.mkdir(parents=True)
    np.save(alarm_val_dir / "index.npy", np.column_stack([r, t0, s]).astype(np.int64))
    n = len(r)
    fut_cv = np.zeros((n, 30, 2), dtype=np.float32)
    for i in range(n):
        tc = int(t0[i]) + 19
        fut_cv[i] = rel_xy[r[i], s[i], tc, :][None, :]
    np.save(alarm_val_dir / "pred_cv.npy", fut_cv)
    np.save(alarm_val_dir / "pred_e2-p25-s0.npy", fut_cv + 0.1)

    model = _FakeSimpl(d=16).eval()
    out_dir = tmp_path / "simpl_out"
    inf = run_simpl_inference_with_model(
        model=model,
        av2_val_dir=ws["av2_val"],
        cache_val_dir=val_shard,
        alarm_val_dir=alarm_val_dir,
        out_dir=out_dir,
        eval_timesteps=(49,),
        map_mode="both",
        batch_size=2,
        device="cpu",
    )
    assert inf["hdmap_npz"].is_file() and inf["nomap_npz"].is_file() and inf["latency_json"].is_file()

    # Build minimal v1/v2 alarm/prob tables at tc=49 for comparison
    seq_lut = dict(zip(seq_df["row"], seq_df["seq_id"]))
    trk_lut = {(int(rr), int(ss)): str(tt) for rr, ss, tt in zip(trk_df["row"], trk_df["slot"], trk_df["track_id"])}
    tc_mask = (t0 + 19) == 49
    base_tc49 = pd.DataFrame({
        "seq_id": [str(seq_lut[int(rr)]) for rr in r[tc_mask]],
        "track_id": [trk_lut[(int(rr), int(ss))] for rr, ss in zip(r[tc_mask], s[tc_mask])],
        "timestep": np.full(int(tc_mask.sum()), 49, dtype=np.int64),
    })

    tables_dir = tmp_path / "results" / "tables"
    figures_dir = tmp_path / "results" / "figures"
    written = evaluate_simpl_benchmark(
        hdmap_npz=inf["hdmap_npz"],
        nomap_npz=inf["nomap_npz"],
        latency_json=inf["latency_json"],
        cache_val_dir=val_shard,
        alarm_val_dir=alarm_val_dir,
        labels_val_csv=ws["val_labels_csv"],
        hardneg_val_csv=ws["val_hardneg_csv"],
        exclude_val_csvs=[],
        sehyun_dir=ws["sehyun_dir"],
        baseline_alarms={
            "M1": base_tc49.assign(alarm=0),
            "M3": base_tc49.assign(alarm=0),
            "Oracle": base_tc49.assign(alarm=0),
        },
        prob_models={
            "M5": (base_tc49.assign(prob=0.1), 0.5),
            "M6 (v1)": (base_tc49.assign(prob=0.2), 0.5),
            "M6-v2": (base_tc49.assign(prob=0.25), 0.5),
        },
        tables_dir=tables_dir,
        figures_dir=figures_dir,
        e2_seeds=(0,),
    )
    assert (tables_dir / "opensource_traj_comparison.csv").is_file()
    assert (tables_dir / "opensource_alarm_tc49.csv").is_file()
    assert (tables_dir / "opensource_system_comparison.csv").is_file()
    assert (figures_dir / "opensource_comparison.png").is_file()
    assert AV2_ATTRIBUTION in (tables_dir / "opensource_traj_comparison.md").read_text(encoding="utf-8")
    assert AV2_ATTRIBUTION in (tables_dir / "opensource_alarm_tc49.md").read_text(encoding="utf-8")
    sys_df = pd.read_csv(tables_dir / "opensource_system_comparison.csv")
    assert len(sys_df) == 5


class _MiniSftLayer(nn.Module):
    """Exact structural twin of SIMPL's `SftLayer` for verifying `_batched_sft_fast` equivalence."""

    def __init__(self, d: int = 16, n_head: int = 4, update_edge: bool = True) -> None:
        super().__init__()
        self.update_edge = update_edge
        self.proj_memory = nn.Sequential(nn.Linear(3 * d, d), nn.LayerNorm(d), nn.ReLU())
        if update_edge:
            self.proj_edge = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.ReLU())
            self.norm_edge = nn.LayerNorm(d)
        self.multihead_attn = nn.MultiheadAttention(d, n_head, dropout=0.0, batch_first=False)
        self.linear1 = nn.Linear(d, 2 * d)
        self.dropout = nn.Dropout(0.0)
        self.linear2 = nn.Linear(2 * d, d)
        self.norm2 = nn.LayerNorm(d)
        self.norm3 = nn.LayerNorm(d)
        self.dropout2 = nn.Dropout(0.0)
        self.dropout3 = nn.Dropout(0.0)
        self.activation = nn.ReLU()

    def _ff_block(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout3(self.linear2(self.dropout(self.activation(self.linear1(x)))))

    def forward(self, node: torch.Tensor, edge: torch.Tensor, edge_mask=None):
        n = node.shape[0]
        src_x = node.unsqueeze(0).repeat(n, 1, 1)
        tar_x = node.unsqueeze(1).repeat(1, n, 1)
        mem = self.proj_memory(torch.cat([edge, src_x, tar_x], dim=-1))
        if self.update_edge:
            edge = self.norm_edge(edge + self.proj_edge(mem))
        x_in = node.unsqueeze(0)
        x_p, _ = self.multihead_attn(x_in, mem, mem, need_weights=False)
        x = self.norm2(x_in + x_p).squeeze(0)
        x = self.norm3(x + self._ff_block(x))
        return x, edge, None


class _MiniSFT(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.fusion = nn.ModuleList([_MiniSftLayer(d, 4, True), _MiniSftLayer(d, 4, False)])

    def forward(self, x: torch.Tensor, edge: torch.Tensor, mask=None):
        for mod in self.fusion:
            x, edge, _ = mod(x, edge, mask)
        return x, None


def test_sliding_preprocess_and_batched_sft_match_reference_exactly(tmp_path):
    from tsum.sota.simpl_adapter import (
        _batched_sft_fast,
        _get_rpe_torch_batched,
        _parse_scenario_once,
        _slice_parsed_scenario_at_tc,
        collate_simpl_samples,
        preprocess_av2_scenario_for_simpl,
        simpl_forward_flexible,
    )

    ws = make_mock_workspace(tmp_path, n_seqs=2)
    seq_id = ws["cutin_seq_id"]
    scen_dir = ws["av2_val"] / seq_id

    ref_49 = preprocess_av2_scenario_for_simpl(scen_dir, seq_id, tc=49, required_track_ids={"cutin_veh"}, include_map=True)
    ref_55 = preprocess_av2_scenario_for_simpl(scen_dir, seq_id, tc=55, required_track_ids={"cutin_veh"}, include_map=True)

    parsed = _parse_scenario_once(scen_dir, seq_id, include_map=True)
    sl_49 = _slice_parsed_scenario_at_tc(parsed, 49, {"cutin_veh"})
    sl_55 = _slice_parsed_scenario_at_tc(parsed, 55, {"cutin_veh"})

    for ref, sl in ((ref_49, sl_49), (ref_55, sl_55)):
        assert ref["trajs_tid"] == sl["trajs_tid"]
        np.testing.assert_allclose(sl["actors"], ref["actors"], atol=1e-5)
        np.testing.assert_allclose(parsed["lanes_local"], ref["lanes"], atol=1e-5)
        np.testing.assert_allclose(sl["trajs_ctrs"], ref["trajs_ctrs"], atol=1e-5)
        np.testing.assert_allclose(sl["trajs_vecs"], ref["trajs_vecs"], atol=1e-5)

        sc_c = np.concatenate([sl["trajs_ctrs"], sl["lane_ctrs"]], axis=0).astype(np.float32)
        sc_v = np.concatenate([sl["trajs_vecs"], sl["lane_vecs"]], axis=0).astype(np.float32)
        rpe_t = _get_rpe_torch_batched(torch.from_numpy(sc_c)[None], torch.from_numpy(sc_v)[None])[0].numpy()
        np.testing.assert_allclose(rpe_t, ref["rpe_scene"], atol=1e-4)

    # Verify `_batched_sft_fast` matches sequential SFT layers on padded variable-size batch
    torch.manual_seed(7)
    model = _FakeSimpl(d=16).eval()
    model.fusion_net.fuse_scene = _MiniSFT(d=16).eval()

    b_ref = collate_simpl_samples([ref_49, ref_55])
    with torch.no_grad():
        c_ref, r_ref = simpl_forward_flexible(model, b_ref, no_map=False, device="cpu")
        a_p = model.fusion_net.proj_actor(model.actor_net(b_ref["ACTORS"]))
        l_p = model.fusion_net.proj_lane(model.lane_net(b_ref["LANES"]))
        ns = [len(a) + len(l) for a, l in zip(b_ref["ACTOR_IDCS"], b_ref["LANE_IDCS"])]
        nmax = max(ns)
        nodes = torch.zeros((2, nmax, 16))
        rpe5 = torch.zeros((2, 5, nmax, nmax))
        pad = torch.ones((2, nmax), dtype=torch.bool)
        for bi, (ai, li, rp) in enumerate(zip(b_ref["ACTOR_IDCS"], b_ref["LANE_IDCS"], b_ref["RPE"])):
            nn_b = len(ai) + len(li)
            nodes[bi, :nn_b] = torch.cat([a_p[ai], l_p[li]], dim=0)
            rpe5[bi, :, :nn_b, :nn_b] = rp["scene"]
            pad[bi, :nn_b] = False
        out_b = _batched_sft_fast(model.fusion_net, nodes, rpe5, pad)
        fused = torch.cat([out_b[bi, :len(ai)] for bi, ai in enumerate(b_ref["ACTOR_IDCS"])], dim=0)
        c_bat, r_bat, _ = model.pred_net(fused, b_ref["ACTOR_IDCS"])

    for a, b in zip(r_ref, r_bat):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
    for a, b in zip(c_ref, c_bat):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


def test_sliding_simpl_mock_e2e_generates_event_tables_and_pr_figure(tmp_path):
    from tsum.models.m4_rule import _build_non_frag_alarm_index
    from tsum.sota.simpl_adapter import (
        evaluate_simpl_sliding_benchmark,
        run_simpl_sliding_alarms_with_model,
    )

    ws = make_mock_workspace(tmp_path, n_seqs=2)
    val_shard = ws["cache_root"] / "val"
    seq_df = pd.read_parquet(val_shard / "seq_ids.parquet")
    trk_df = pd.read_parquet(val_shard / "track_ids.parquet")
    rel_xy = np.load(val_shard / "rel_xy.npy", mmap_mode="r")
    valid = np.load(val_shard / "valid.npy", mmap_mode="r")
    agent_meta = np.load(val_shard / "agent_meta.npy", mmap_mode="r")

    r, t0, s = _build_non_frag_alarm_index(rel_xy, valid, agent_meta)
    alarm_val_dir = tmp_path / "alarm_val"
    alarm_val_dir.mkdir(parents=True)
    np.save(alarm_val_dir / "index.npy", np.column_stack([r, t0, s]).astype(np.int64))

    model = _FakeSimpl(d=16).eval()
    sl_out = run_simpl_sliding_alarms_with_model(
        model=model,
        av2_val_dir=ws["av2_val"],
        cache_val_dir=val_shard,
        alarm_val_dir=alarm_val_dir,
        sehyun_dir=ws["sehyun_dir"],
        out_dir=tmp_path / "sl_out",
        eval_timesteps=(49, 52, 55),
        map_mode="both",
        device="cpu",
        chunk_scenes=1,
        use_fp16=False,
    )
    assert sl_out["hdmap_npz"].is_file() and sl_out["nomap_npz"].is_file() and sl_out["summary_json"].is_file()

    seq_lut = dict(zip(seq_df["row"], seq_df["seq_id"]))
    trk_lut = {(int(rr), int(ss)): str(tt) for rr, ss, tt in zip(trk_df["row"], trk_df["slot"], trk_df["track_id"])}
    tc_arr = t0 + 19
    sel = np.isin(tc_arr, [49, 52, 55])
    base_df = pd.DataFrame({
        "seq_id": [str(seq_lut[int(rr)]) for rr in r[sel]],
        "track_id": [trk_lut[(int(rr), int(ss))] for rr, ss in zip(r[sel], s[sel])],
        "timestep": tc_arr[sel].astype(np.int64),
    })
    written = evaluate_simpl_sliding_benchmark(
        hdmap_sliding_npz=sl_out["hdmap_npz"],
        nomap_sliding_npz=sl_out["nomap_npz"],
        cache_val_dir=val_shard,
        labels_val_csv=ws["val_labels_csv"],
        hardneg_val_csv=ws["val_hardneg_csv"],
        exclude_val_dir=None,
        sehyun_dir=ws["sehyun_dir"],
        baseline_alarms={"M3 (E2 s0+Rule)": base_df.assign(alarm=0)},
        prob_models={"M6-v2 @ Op-HighRecall": (base_df.assign(prob=0.3), 0.5, True)},
        tables_dir=tmp_path / "results/tables",
        figures_dir=tmp_path / "results/figures",
        past_v2_val_df=base_df.assign(v_abs_10=0.2),
        n_boot=20,
    )
    assert written["event_csv"].is_file()
    assert written["straight_curve_csv"].is_file()
    assert written["pr_figure"].is_file()
    assert AV2_ATTRIBUTION in (tmp_path / "results/tables/opensource_sliding_event_comparison.md").read_text(encoding="utf-8")
