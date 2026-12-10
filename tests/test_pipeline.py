"""Unit tests for shell annotation, epistasis math, rescue labels, and split leakage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_utils import (
    PROCESSED_COLUMNS,
    TAU_DEL,
    TAU_RESCUE,
    annotate_ctxm14_shells,
    annotate_gb1_shells,
    annotate_trpb_shells,
    assign_shell,
    compute_epistasis,
    orient_and_standardize,
)
from src.splits import (
    held_out_pairs_split,
    held_out_rescue_split,
    verify_held_out_pairs_no_leakage,
    verify_held_out_rescue_no_leakage,
)

RAW_DIR = Path("data/raw")


def test_assign_shell_boundaries() -> None:
    assert assign_shell(0.0) == "1st"
    assert assign_shell(4.999) == "1st"
    assert assign_shell(5.0) == "2nd"
    assert assign_shell(9.0) == "2nd"
    assert assign_shell(9.001) == "distal"


def test_epistasis_math_and_rescue_labeling() -> None:
    # Exact formula: delta_epi = y_ab - (y_a + y_b - y_wt)
    assert np.isclose(compute_epistasis(y_ab=-0.1, y_a=-0.8, y_b=-0.2, y_wt=0.0), 0.9)
    assert np.isclose(compute_epistasis(y_ab=0.5, y_a=0.2, y_b=0.3, y_wt=1.0), 1.0)

    df = pd.DataFrame(
        [
            # 2nd listed before 1st -> should swap so pos_a=70 (1st), pos_b=104 (2nd), rescue=1
            (104, 70, "N", "S", "D", "A", "2nd", "1st", 0.0, -0.05, -0.80, -0.10),
            # deleterious 1st-shell NOT restored (y_ab <= tau_rescue) -> rescue=0
            (70, 104, "S", "N", "A", "E", "1st", "2nd", 0.0, -0.80, -0.05, -0.20),
            # deleterious 1st-shell with negative epistasis despite y_ab > tau_rescue -> rescue=0
            (70, 104, "S", "N", "A", "K", "1st", "2nd", 0.0, -0.40, 0.50, -0.05),
            # 2nd-2nd pair cannot be a 1st-shell rescue -> rescue=0
            (238, 104, "G", "N", "S", "D", "2nd", "2nd", 0.0, -0.80, -0.05, -0.05),
        ],
        columns=[
            "pos_a",
            "pos_b",
            "wt_a",
            "wt_b",
            "mut_a",
            "mut_b",
            "shell_a",
            "shell_b",
            "y_wt",
            "y_a",
            "y_b",
            "y_ab",
        ],
    )
    std = orient_and_standardize(df, dataset_name="test_ds")
    assert list(std.columns) == PROCESSED_COLUMNS

    # Row 0 (after sorting by pos_a, pos_b): pos_a=70, pos_b=104, mut_a=A, mut_b=D -> rescue=1
    r_res = std[(std["pos_a"] == 70) & (std["pos_b"] == 104) & (std["mut_b"] == "D")].iloc[0]
    assert r_res["shell_a"] == "1st" and r_res["shell_b"] == "2nd"
    assert r_res["shell_pair"] == "1st-2nd"
    assert np.isclose(r_res["delta_epi"], 0.75)
    assert r_res["is_rescue"] == 1

    # Row with y_ab = -0.20 <= TAU_RESCUE (-0.15) -> rescue=0
    r_no1 = std[(std["pos_a"] == 70) & (std["mut_b"] == "E")].iloc[0]
    assert r_no1["is_rescue"] == 0

    # Row with delta_epi = -0.15 < 0 -> rescue=0
    r_no2 = std[(std["pos_a"] == 70) & (std["mut_b"] == "K")].iloc[0]
    assert r_no2["delta_epi"] < 0
    assert r_no2["is_rescue"] == 0

    # 2nd-2nd row oriented so pos_a=104 < pos_b=238, rescue=0
    r_22 = std[std["shell_pair"] == "2nd-2nd"].iloc[0]
    assert r_22["pos_a"] == 104 and r_22["pos_b"] == 238
    assert r_22["is_rescue"] == 0


def test_real_pdb_shell_annotations() -> None:
    if not (RAW_DIR / "1YLT.pdb").exists():
        pytest.skip("Raw PDB files not downloaded")

    sh_ctxm, d_ctxm = annotate_ctxm14_shells(RAW_DIR / "1YLT.pdb")
    assert sh_ctxm[70] == "1st" and d_ctxm[70] == 0.0
    assert sh_ctxm[104] == "2nd" and 5.0 <= d_ctxm[104] <= 9.0
    assert sh_ctxm[276] == "distal" and d_ctxm[276] > 9.0

    sh_trpb, d_trpb = annotate_trpb_shells(RAW_DIR / "8VHH.pdb")
    assert sh_trpb[228] == "1st" and d_trpb[228] < 5.0
    assert sh_trpb[227] == "1st" and d_trpb[227] < 5.0
    assert sh_trpb[184] == "2nd" and 5.0 <= d_trpb[184] <= 9.0
    assert sh_trpb[183] == "distal" and d_trpb[183] > 9.0

    sh_gb1, d_gb1 = annotate_gb1_shells(RAW_DIR / "1FCC.pdb")
    assert len(sh_gb1) == 55
    assert sum(v == "1st" for v in sh_gb1.values()) == 18
    assert sum(v == "2nd" for v in sh_gb1.values()) == 21
    assert sum(v == "distal" for v in sh_gb1.values()) == 16


def test_leakage_detectors_catch_injected_leakage() -> None:
    # Build tiny synthetic dataset and confirm leakage assertions fail when corrupted
    rows = []
    for p1, s1 in [(1, "1st"), (2, "1st"), (3, "1st")]:
        for p2, s2 in [(10, "2nd"), (11, "2nd"), (12, "2nd")]:
            for ma in ["A", "C", "D"]:
                for mb in ["G", "H"]:
                    yab = -0.05 if (ma in ("A", "C", "D") and mb == "G") else -0.9
                    rows.append((p1, p2, "V", "L", ma, mb, s1, s2, 0.0, -0.8, -0.05, yab))
    df = orient_and_standardize(
        pd.DataFrame(
            rows,
            columns=[
                "pos_a", "pos_b", "wt_a", "wt_b", "mut_a", "mut_b",
                "shell_a", "shell_b", "y_wt", "y_a", "y_b", "y_ab",
            ],
        ),
        dataset_name="synth",
    )

    s_pairs = held_out_pairs_split(df, seed=42)
    verify_held_out_pairs_no_leakage(df, s_pairs)
    # Inject a leaked test row into train_idx -> must raise AssertionError
    bad_pairs = type(s_pairs)(
        split_name=s_pairs.split_name,
        train_idx=np.append(s_pairs.train_idx, s_pairs.test_idx[0]),
        val_idx=s_pairs.val_idx,
        test_idx=s_pairs.test_idx[1:],
        metadata=s_pairs.metadata,
    )
    with pytest.raises(AssertionError):
        verify_held_out_pairs_no_leakage(df, bad_pairs)

    s_res = held_out_rescue_split(df, seed=42)
    verify_held_out_rescue_no_leakage(df, s_res)
    bad_res = type(s_res)(
        split_name=s_res.split_name,
        train_idx=np.append(s_res.train_idx, s_res.test_idx[0]),
        val_idx=s_res.val_idx,
        test_idx=s_res.test_idx[1:],
        metadata=s_res.metadata,
    )
    with pytest.raises(AssertionError):
        verify_held_out_rescue_no_leakage(df, bad_res)


def test_cached_features_shapes_and_finite() -> None:
    from src.features import GEOM_FEATURE_NAMES, TABULAR_FEATURE_NAMES, FeatureStore

    cache_dir = Path("data/cache")
    if not (cache_dir / "gb1_esm2.pt").exists():
        pytest.skip("Feature cache not generated yet")

    store = FeatureStore(cache_dir)
    sample_frames = []
    for name in ["ctxm14_amp", "ctxm14_ctx", "trpb", "gb1"]:
        df = pd.read_csv(Path("data/processed") / f"{name}.csv").head(50)
        sample_frames.append(df)
        bundle = store.build_features(df)
        bundle.verify_finite()
        assert bundle.delta_h_a.shape == (len(df), 480)
        assert bundle.delta_h_b.shape == (len(df), 480)
        assert bundle.geom.shape == (len(df), len(GEOM_FEATURE_NAMES))
        assert bundle.tabular.shape == (len(df), len(TABULAR_FEATURE_NAMES))
        assert bundle.zero_shot_llr_sum.shape == (len(df),)
        # Confirm shell_pair one-hot sums to exactly 1.0 per row
        assert np.allclose(bundle.geom[:, 6:].sum(axis=1), 1.0)
        # Confirm Cb-Cb and min_heavy_dist are strictly positive for distinct positions
        assert (bundle.geom[:, 0] > 0.0).all()
        assert (bundle.geom[:, 1] > 0.0).all()

    # Multi-protein combined DataFrame (as used in LOPO)
    multi_df = pd.concat(sample_frames, ignore_index=True)
    multi_bundle = store.build_features(multi_df)
    multi_bundle.verify_finite()
    assert multi_bundle.delta_h_a.shape == (len(multi_df), 480)


def test_metrics_and_baselines_end_to_end(tmp_path: Path) -> None:
    from src.features import FeatureBundle
    from src.metrics import evaluate_predictions, top_k_rescue_hit_rates
    from src.models import AdditiveBaseline, LightGBMEpistasisModel, ZeroShotESM2Baseline

    # Construct a controlled 2-query deleterious 1st-shell test frame
    rows = []
    for i, m2 in enumerate(["A", "C", "D", "E", "F", "G"]):
        # Query 1: (70, A) rescued only by m2='G'
        yab1 = -0.05 if m2 == "G" else -1.2
        rows.append((70, 104, "S", "N", "A", m2, "1st", "2nd", 0.0, -0.9, -0.1, yab1))
        # Query 2: (70, C) rescued only by m2='F'
        yab2 = -0.02 if m2 == "F" else -1.1
        rows.append((70, 104, "S", "N", "C", m2, "1st", "2nd", 0.0, -0.8, -0.1, yab2))

    df = orient_and_standardize(
        pd.DataFrame(
            rows,
            columns=[
                "pos_a", "pos_b", "wt_a", "wt_b", "mut_a", "mut_b",
                "shell_a", "shell_b", "y_wt", "y_a", "y_b", "y_ab",
            ],
        ),
        dataset_name="synth_eval",
    )

    # Perfect rescue ranking -> AUROC=1, AUPRC=1, Top-1 & Top-5 = 1.0
    perfect_scores = df["y_ab"].to_numpy()
    m_perf = evaluate_predictions(df, y_ab_pred=perfect_scores, delta_epi_pred=df["delta_epi"].to_numpy())
    assert np.isclose(m_perf["spearman_y_ab"], 1.0)
    assert np.isclose(m_perf["rmse_y_ab"], 0.0)
    assert np.isclose(m_perf["auroc"], 1.0)
    assert np.isclose(m_perf["auprc"], 1.0)
    assert np.isclose(m_perf["top5_hit_rate"], 1.0)
    hits_1 = top_k_rescue_hit_rates(df, perfect_scores, ks=(1, 2))
    assert np.isclose(hits_1[1], 1.0)

    # Baseline interfaces & LightGBM save/load round-trip
    rng = np.random.default_rng(42)
    n = len(df)
    dummy_bundle = FeatureBundle(
        delta_h_a=rng.normal(size=(n, 16)).astype(np.float32),
        delta_h_b=rng.normal(size=(n, 16)).astype(np.float32),
        geom=rng.normal(size=(n, 12)).astype(np.float32),
        tabular=rng.normal(size=(n, 98)).astype(np.float32),
        zero_shot_llr_a=rng.normal(size=(n,)).astype(np.float32),
        zero_shot_llr_b=rng.normal(size=(n,)).astype(np.float32),
        zero_shot_llr_sum=rng.normal(size=(n,)).astype(np.float32),
    )

    p_add = AdditiveBaseline().predict(df)
    assert np.allclose(p_add.delta_epi_pred, 0.0)
    assert np.allclose(p_add.y_ab_pred, df["y_a"] + df["y_b"] - df["y_wt"])

    p_zs = ZeroShotESM2Baseline().predict(df, dummy_bundle)
    assert np.allclose(p_zs.y_ab_pred, dummy_bundle.zero_shot_llr_sum)
    assert not p_zs.calibrated_y_ab

    lgb_m = LightGBMEpistasisModel(seed=42, n_estimators=20, min_child_samples=2)
    lgb_m.fit(dummy_bundle.tabular, df["delta_epi"].to_numpy())
    p1 = lgb_m.predict(df, dummy_bundle)
    ckpt = tmp_path / "lgb.joblib"
    lgb_m.save(ckpt)
    p2 = LightGBMEpistasisModel.load(ckpt).predict(df, dummy_bundle)
    assert np.allclose(p1.delta_epi_pred, p2.delta_epi_pred)
    assert np.allclose(p1.y_ab_pred, p2.y_ab_pred)


@pytest.mark.parametrize("use_3d", [False, True])
def test_pytorch_interaction_net_train_save_load(tmp_path: Path, use_3d: bool) -> None:
    import torch
    from src.features import FeatureBundle
    from src.models import PyTorchEpistasisModel

    rng = np.random.default_rng(42)
    n = 32
    rows = [
        (70, 104, "S", "N", "A", "G", "1st", "2nd", 0.0, -0.8, -0.1, float(rng.normal(-0.5, 0.3)))
        for _ in range(n)
    ]
    df = orient_and_standardize(
        pd.DataFrame(
            rows,
            columns=[
                "pos_a", "pos_b", "wt_a", "wt_b", "mut_a", "mut_b",
                "shell_a", "shell_b", "y_wt", "y_a", "y_b", "y_ab",
            ],
        ),
        dataset_name="synth_pt",
    )
    bundle = FeatureBundle(
        delta_h_a=rng.normal(size=(n, 32)).astype(np.float32),
        delta_h_b=rng.normal(size=(n, 32)).astype(np.float32),
        geom=rng.normal(size=(n, 12)).astype(np.float32),
        tabular=rng.normal(size=(n, 98)).astype(np.float32),
        zero_shot_llr_a=rng.normal(size=(n,)).astype(np.float32),
        zero_shot_llr_b=rng.normal(size=(n,)).astype(np.float32),
        zero_shot_llr_sum=rng.normal(size=(n,)).astype(np.float32),
    )

    model = PyTorchEpistasisModel(
        use_3d=use_3d,
        embed_dim=32,
        geom_dim=12,
        proj_dim=16,
        max_epochs=3,
        patience=2,
        batch_size=16,
        seed=42,
        device=torch.device("cpu"),
    )
    y = df["delta_epi"].to_numpy()
    model.fit(
        bundle.delta_h_a[:24], bundle.delta_h_b[:24], bundle.geom[:24], y[:24],
        bundle.delta_h_a[24:], bundle.delta_h_b[24:], bundle.geom[24:], y[24:],
    )
    preds_before = model.predict(df, bundle)
    assert np.isfinite(preds_before.delta_epi_pred).all()
    assert np.isfinite(preds_before.y_ab_pred).all()

    ckpt = tmp_path / f"pt_{use_3d}.pt"
    model.save(ckpt)
    loaded = PyTorchEpistasisModel.load(ckpt, device=torch.device("cpu"))
    preds_after = loaded.predict(df, bundle)
    assert np.allclose(preds_before.delta_epi_pred, preds_after.delta_epi_pred, atol=1e-5)
    assert np.allclose(preds_before.y_ab_pred, preds_after.y_ab_pred, atol=1e-5)


def test_streamlit_demo_headless_smoke() -> None:
    if not (Path("results/checkpoints/gb1_pytorch_seq_plus_3d.pt")).exists():
        pytest.skip("Saved checkpoints not present yet")

    from streamlit.testing.v1 import AppTest

    demo_path = Path(__file__).resolve().parents[1] / "app" / "demo.py"
    at = AppTest.from_file(demo_path, default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit demo error on default dataset: {at.exception}"

    # Exercise fragment-local viewer controls (by_site + all_muts modes, focus selectbox, color modes, overlays, recenter)
    at.selectbox(key="focus_cand_select").select(1).run()
    assert not at.exception, f"Error changing focus_cand_select in by_site mode: {at.exception}"
    assert at.session_state["focused_cand_idx"] == 1

    at.segmented_control(key="table_view_mode").set_value("all_muts").run()
    assert not at.exception, f"Error switching table_view_mode to all_muts: {at.exception}"

    at.segmented_control(key="table_view_mode").set_value("by_site").run()
    assert not at.exception, f"Error switching table_view_mode back to by_site: {at.exception}"

    at.segmented_control(key="viewer_color_mode").set_value("substrate").run()
    assert not at.exception, f"Error switching color_mode to substrate: {at.exception}"

    at.segmented_control(key="viewer_color_mode").set_value("epistasis").run()
    assert not at.exception, f"Error switching color_mode to epistasis: {at.exception}"

    for toggle_key, val in [
        ("show_all_first_shell", False),
        ("show_all_first_shell", True),
        ("show_all_labels", False),
        ("show_all_distances", True),
        ("show_surface", True),
        ("show_all_shells", True),
        ("spin_enabled", True),
    ]:
        at.toggle(key=toggle_key).set_value(val).run()
        assert not at.exception, f"Error toggling {toggle_key}: {at.exception}"

    prev_recenter = at.session_state["recenter_seq"]
    at.button(key="recenter_view_btn").click().run()
    assert not at.exception, f"Error clicking recenter_view_btn: {at.exception}"
    assert at.session_state["recenter_seq"] == prev_recenter + 1

    # Switch datasets including substrate->non-substrate fallback and new kras_raf1 dataset
    for ds_key in ["ctxm14_ctx", "trpb", "gb1", "kras_raf1"]:
        at.sidebar.selectbox[0].select(ds_key).run()
        assert not at.exception, f"Streamlit demo error on {ds_key}: {at.exception}"

    # Verify query-param deep links seed dataset and top_k cleanly via formatted option labels
    at_qp = AppTest.from_file(demo_path, default_timeout=30)
    at_qp.query_params["dataset"] = "TrpB Active Site (Tm9D8*)"
    at_qp.query_params["top_k"] = "8"
    at_qp.run()
    assert not at_qp.exception, f"Query-param deep-link error: {at_qp.exception}"
    assert at_qp.session_state["dataset"] == "trpb"
    assert at_qp.session_state["mut"] == "S228G"
    assert at_qp.session_state["top_k"] == 8

    # Verify substrate-specific holo PDB ligands and dark background in py3Dmol HTML
    import app.demo as demo

    html_amp = demo.build_py3dmol_html("ctxm14_amp", 105, "Y", "W", 106, "N", "Y", 5.2)
    assert "0x0e1117" in html_amp and "AIX" in html_amp and "Ampicillin (AIX)" in html_amp
    html_ctx = demo.build_py3dmol_html("ctxm14_ctx", 105, "Y", "W", 106, "N", "Q", 5.2)
    assert "0x0e1117" in html_ctx and "CE3" in html_ctx and "Cefotaxime (CE3)" in html_ctx


def test_mol3d_viewer_payload_simultaneous_residues() -> None:
    if not (Path("results/checkpoints/gb1_pytorch_seq_plus_3d.pt")).exists():
        pytest.skip("Saved checkpoints not present yet")

    import app.demo as demo
    from app.charts import (
        build_ablation_bar_option,
        build_benchmark_bar_option,
        build_ctxm14_substrate_echarts,
        build_model_comparison_option,
        build_position_aa_profile_option,
        build_topk_curve_option,
    )
    from app.mol3d_viewer import (
        build_viewer_payload,
        load_pdb_structure_cache,
        summarize_second_shell_sites,
    )

    # Verify site-level aggregation eliminates duplicate positions and populates advantageous hover mutations
    amp_ranked = demo.cached_rank_second_shell_rescues("ctxm14_amp", "pytorch_seq_plus_3d", pos_a=105, mut_a="W")
    amp_sites = summarize_second_shell_sites(amp_ranked)
    assert len(amp_sites) == amp_ranked["pos_b"].nunique() == 3
    assert int(amp_sites.loc[amp_sites["pos_b"] == 106, "n_advantageous"].iloc[0]) > 5

    amp_fs_summaries = demo.cached_first_shell_sites("ctxm14_amp")
    assert len(amp_fs_summaries) == 12
    amp_payload = build_viewer_payload(
        dataset_key="ctxm14_amp",
        top_df=amp_ranked.head(10),
        focused_idx=0,
        pos_a=105,
        wt_a="Y",
        mut_a="W",
        meta=demo.load_protein_meta()["ctxm14"],
        pdb_path=demo.get_viewer_pdb_path("ctxm14_amp"),
        full_ranked_df=amp_ranked,
        display_pos_b=amp_sites["pos_b"].tolist(),
        focused_pos_b_override=106,
        first_shell_site_summaries=amp_fs_summaries,
        show_all_first_shell=True,
        ligand_cfg=demo.CTXM14_LIGAND_VIEWER_CFG["ctxm14_amp"],
    )
    assert len(amp_payload["first_shell_sites"]) == 12
    assert sum(1 for s in amp_payload["first_shell_sites"] if s["is_active"]) == 1
    assert any(s["pos_a"] == 105 and s["is_active"] for s in amp_payload["first_shell_sites"])
    site_106 = next(s for s in amp_payload["second_shell_sites"] if s["pos_b"] == 106)
    assert len(site_106["hover_muts"]) >= 5
    assert all("fitness_gain" in m and "pred_delta_epi" in m for m in site_106["hover_muts"])

    meta_all = demo.load_protein_meta()

    # 1. Stripped PDB cache removes HOH waters while keeping ligand & CB/CA coords
    amp_pdb = demo.get_viewer_pdb_path("ctxm14_amp")
    pdb_cache = load_pdb_structure_cache(str(amp_pdb), "A", ligand_resn="AIX")
    assert " HOH " not in pdb_cache["pdb_text"]
    assert "AIX" in pdb_cache["pdb_text"]
    assert pdb_cache["ligand_centroid"] is not None
    assert len(pdb_cache["cb_ca_coords"]) > 200

    # 2. Simultaneous Top-K 2nd-shell payload on GB1 includes multiple distinct sites,
    #    multi-row compared sites, epistasis coloring, overlays, and stable pdb_key.
    gb1_ranked = demo.cached_rank_second_shell_rescues("gb1", "pytorch_seq_plus_3d", pos_a=39, mut_a="A")
    gb1_top = gb1_ranked.head(10)
    gb1_pdb = demo.get_viewer_pdb_path("gb1")
    first_shells, second_shells = demo.get_dataset_shell_positions("gb1")
    p0 = build_viewer_payload(
        dataset_key="gb1",
        top_df=gb1_top,
        focused_idx=0,
        pos_a=39,
        wt_a="V",
        mut_a="A",
        meta=meta_all["gb1"],
        pdb_path=gb1_pdb,
        compared_indices=[1, 3],
        color_mode="epistasis",
        all_first_shell_dms=first_shells,
        all_second_shell_dms=second_shells,
        show_all_labels=True,
        show_all_distances=True,
        show_surface=True,
        show_all_shells=True,
        spin_enabled=True,
        recenter_seq=0,
    )
    p1 = build_viewer_payload(
        dataset_key="gb1",
        top_df=gb1_top,
        focused_idx=2,
        pos_a=39,
        wt_a="V",
        mut_a="A",
        meta=meta_all["gb1"],
        pdb_path=gb1_pdb,
        color_mode="substrate",  # should fall back to rank on non-ctxm14 protein
        show_all_labels=False,
        recenter_seq=1,
    )
    unique_pos_b = set(gb1_top["pos_b"].astype(int).tolist())
    assert {s["pos_b"] for s in p0["second_shell_sites"]} == unique_pos_b
    assert len(p0["second_shell_sites"]) > 1
    assert sum(1 for s in p0["second_shell_sites"] if s["is_focused"]) == 1
    assert p0["color_mode"] == "epistasis"
    assert p1["color_mode"] == "rank"
    assert p0["show_surface"] is True and p0["show_all_distances"] is True and p0["spin_enabled"] is True
    assert len(p0["all_first_shell_pdb"]) > 0 and len(p0["all_second_shell_pdb"]) > 0
    assert p0["pdb_key"] == p1["pdb_key"]
    assert p0["focused"]["label"] == str(gb1_top.iloc[0]["rescue_mut"])
    assert p1["focused"]["label"] == str(gb1_top.iloc[2]["rescue_mut"])

    # 3. Verify all ECharts chart option builders produce valid non-empty series
    aa_opt, aa_df = build_position_aa_profile_option(gb1_ranked, pos_b=int(gb1_top.iloc[0]["pos_b"]))
    assert len(aa_opt["series"]) == 2 and not aa_df.empty

    cmp_df = demo.cached_model_agreement("gb1", pos_a=39, mut_a="A").head(10)
    cmp_opt = build_model_comparison_option(cmp_df)
    assert len(cmp_opt["series"]) == 4

    sub_df = demo.cached_ctxm14_substrate_comparison(105, "W", "pytorch_seq_plus_3d")
    sub_opt, sub_plot_df = build_ctxm14_substrate_echarts(sub_df, mode="predicted")
    assert len(sub_opt["series"]) >= 2 and len(sub_plot_df) == len(sub_df)

    tables = demo.load_benchmark_tables()
    assert len(build_benchmark_bar_option(tables["benchmark"], dataset_key="ctxm14_amp", metric_col="spearman_delta_epi", metric_label="Spearman")["series"]) == 5
    assert len(build_ablation_bar_option(tables["ablation"], scope="unseen_1st_2nd")["series"]) == 2
    assert len(build_topk_curve_option(tables["topk"], dataset_key="gb1", split_key="held_out_rescue")["series"]) == 5


def test_floor_span_zero_leakage_and_monotonic_global_epistasis(tmp_path: Path) -> None:
    import torch

    from src.features import (
        FeatureBundle,
        compute_single_mutant_context,
        compute_single_mutant_floor_span,
    )
    from src.models import (
        LightGBMEpistasisModel,
        PyTorchEpistasisModel,
        SaturatingMonotonicGlobalEpistasis,
    )

    # 1. Floor span must depend ONLY on single-mutant scores (y_a, y_b, y_wt), never y_ab / delta_epi
    rows = [
        (1, 2, "A", "C", "D", "E", "1st", "2nd", 0.0, -2.5, -0.4, -2.0),
        (1, 3, "A", "G", "F", "H", "1st", "2nd", 0.0, -1.2, -0.8, -1.5),
        (2, 3, "C", "G", "K", "L", "2nd", "2nd", 0.0, -0.2, 0.1, -0.1),
    ]
    df = orient_and_standardize(
        pd.DataFrame(
            rows,
            columns=[
                "pos_a", "pos_b", "wt_a", "wt_b", "mut_a", "mut_b",
                "shell_a", "shell_b", "y_wt", "y_a", "y_b", "y_ab",
            ],
        ),
        dataset_name="synth_lopo",
    )
    df_scrambled = df.copy()
    df_scrambled["y_ab"] = [999.0, -999.0, 42.0]
    df_scrambled["delta_epi"] = [-500.0, 500.0, 123.0]
    span_orig = compute_single_mutant_floor_span(df)
    span_scram = compute_single_mutant_floor_span(df_scrambled)
    assert np.isclose(span_orig, span_scram, atol=0.0) and span_orig > 1.0

    # 2. SaturatingMonotonicGlobalEpistasis must guarantee y_global is strictly non-decreasing in y_a & y_b
    block = SaturatingMonotonicGlobalEpistasis(in_dim=5, n_basis=16).eval()
    grid_a = np.linspace(-2.0, 0.5, 25, dtype=np.float32)
    yb_fixed = np.full_like(grid_a, -0.5)
    s_in = torch.from_numpy(
        np.column_stack([grid_a, yb_fixed, grid_a + yb_fixed, np.minimum(grid_a, yb_fixed), np.maximum(grid_a, yb_fixed)])
    )
    with torch.inference_mode():
        y_global = (s_in[:, 2] + block(s_in)).numpy()
    assert np.all(np.diff(y_global) >= -1e-6), f"Non-monotonic y_global: {np.diff(y_global).min()}"

    # 3. Save/load round-trip for PyTorchEpistasisModel(use_global_epi=True) & monotonic LightGBM
    rng = np.random.default_rng(42)
    n = len(df)
    bundle = FeatureBundle(
        delta_h_a=rng.normal(size=(n, 16)).astype(np.float32),
        delta_h_b=rng.normal(size=(n, 16)).astype(np.float32),
        geom=rng.normal(size=(n, 12)).astype(np.float32),
        tabular=rng.normal(size=(n, 98)).astype(np.float32),
        zero_shot_llr_a=np.zeros(n, dtype=np.float32),
        zero_shot_llr_b=np.zeros(n, dtype=np.float32),
        zero_shot_llr_sum=np.zeros(n, dtype=np.float32),
    )
    s_ctx = compute_single_mutant_context(df, default_span=span_orig)
    y_depi_norm = df["delta_epi"].to_numpy(dtype=np.float64) / span_orig
    y_ab_norm = (df["y_ab"].to_numpy(dtype=np.float64) - df["y_wt"].to_numpy(dtype=np.float64)) / span_orig

    pt = PyTorchEpistasisModel(
        use_3d=True,
        use_global_epi=True,
        embed_dim=16,
        proj_dim=8,
        bilinear_dim=4,
        max_epochs=3,
        patience=2,
        seed=42,
        device=torch.device("cpu"),
    )
    pt.fit(
        bundle.delta_h_a,
        bundle.delta_h_b,
        bundle.geom,
        y_depi_norm,
        bundle.delta_h_a,
        bundle.delta_h_b,
        bundle.geom,
        y_depi_norm,
        single_ctx_tr=s_ctx,
        single_ctx_va=s_ctx,
        phys_tr=bundle.phys,
        phys_va=bundle.phys,
        target_span=span_orig,
    )
    p1 = pt.predict(df, bundle)
    ckpt = pt.save(tmp_path / "lopo_pt.pt")
    p2 = PyTorchEpistasisModel.load(ckpt, device=torch.device("cpu")).predict(df, bundle)
    assert np.allclose(p1.y_ab_pred, p2.y_ab_pred, atol=1e-5)

    lgb_m = LightGBMEpistasisModel(seed=42, n_estimators=10, min_child_samples=1)
    lgb_m.fit(
        bundle.tabular,
        y_ab_norm,
        single_ctx_train=s_ctx,
        target_span=span_orig,
    )
    l1 = lgb_m.predict(df, bundle)
    lckpt = lgb_m.save(tmp_path / "lopo_lgb.joblib")
    l2 = LightGBMEpistasisModel.load(lckpt).predict(df, bundle)
    assert np.allclose(l1.y_ab_pred, l2.y_ab_pred, atol=1e-5)


def test_virtual_2nd_shell_screen_pipeline_and_apptest() -> None:
    """Verify full PDB 2nd-shell x 19 AA virtual screen across all 5 datasets + AppTest UI."""
    if not (Path("data/cache/ctxm14_virtual_2nd_shell.pt")).exists():
        pytest.skip("Virtual 2nd-shell caches not built yet")
    if not (Path("results/checkpoints/ctxm14_amp_pytorch_seq_plus_3d.pt")).exists():
        pytest.skip("Saved checkpoints not present yet")

    import app.demo as demo
    from app.charts import build_model_comparison_option, build_position_aa_profile_option
    from app.mol3d_viewer import summarize_second_shell_sites
    from streamlit.testing.v1 import AppTest

    expected = {
        ("ctxm14_amp", 105, "W"): (43, 817, True),
        ("ctxm14_ctx", 105, "W"): (43, 817, True),
        ("trpb", 228, "G"): (47, 893, True),
        ("gb1", 39, "A"): (21, 399, False),
        ("kras_raf1", 37, "G"): (28, 532, True),
    }

    for (ds_key, pos_a, mut_a), (exp_sites, exp_muts, has_novel_sites) in expected.items():
        ranked_pt = demo.cached_rank_second_shell_rescues(
            ds_key, "pytorch_seq_plus_3d", pos_a=pos_a, mut_a=mut_a, screen_mode="virtual"
        )
        assert len(ranked_pt) == exp_muts, f"{ds_key}: expected {exp_muts} virtual muts, got {len(ranked_pt)}"
        assert ranked_pt["pos_b"].nunique() == exp_sites
        assert np.isfinite(ranked_pt["pred_delta_epi"]).all()
        assert np.isfinite(ranked_pt["pred_y_ab"]).all()
        assert (ranked_pt["pair_status"] != "Measured").any()
        if has_novel_sites:
            assert (ranked_pt["pair_status"] == "Novel site").any()
        else:
            # GB1 has 100% measured single-mutant y_B across all 21 2nd-shell positions
            assert (ranked_pt["y_b_source"] == "Measured").all()

        # Verify LightGBM checkpoint also scores full virtual pool cleanly
        ranked_lgb = demo.cached_rank_second_shell_rescues(
            ds_key,
            "lightgbm",
            pos_a=pos_a,
            mut_a=mut_a,
            screen_mode="virtual",
            rank_by="pred_delta_epi",
            only_untested=True,
        )
        assert not ranked_lgb.empty
        assert (ranked_lgb["pair_status"] != "Measured").all()
        assert np.isfinite(ranked_lgb["pred_delta_epi"]).all()

        # Verify site summary & ECharts builders handle novel NaN experimental rows cleanly
        sites = summarize_second_shell_sites(ranked_pt, rank_by="pred_delta_epi")
        assert len(sites) == exp_sites
        novel_pos = int(ranked_pt.loc[ranked_pt["pair_status"] != "Measured", "pos_b"].iloc[0])
        opt_aa, df_aa = build_position_aa_profile_option(ranked_pt, pos_b=novel_pos)
        assert len(df_aa) == 19
        assert len(opt_aa["series"]) >= 1

        cmp_df = demo.cached_model_agreement(
            ds_key, pos_a=pos_a, mut_a=mut_a, screen_mode="virtual", rank_by="pred_delta_epi"
        )
        opt_cmp = build_model_comparison_option(cmp_df.head(10), rank_by="pred_delta_epi")
        assert len(opt_cmp["series"]) >= 2

    # End-to-end AppTest switching to Virtual screen mode, Real vs. Virtual coloring, Pred Δ_epi ranking, and novel-only toggle
    demo_path = Path(__file__).resolve().parents[1] / "app" / "demo.py"
    at = AppTest.from_file(demo_path, default_timeout=30).run()
    assert not at.exception
    at.segmented_control(key="screen_mode").set_value("virtual").run()
    assert not at.exception, f"Error switching to virtual screen mode: {at.exception}"
    at.segmented_control(key="viewer_color_mode").set_value("source").run()
    assert not at.exception, f"Error switching viewer_color_mode to source: {at.exception}"
    at.segmented_control(key="rank_by").set_value("pred_delta_epi").run()
    assert not at.exception, f"Error switching rank_by to pred_delta_epi: {at.exception}"
    at.toggle(key="only_untested").set_value(True).run()
    assert not at.exception, f"Error toggling only_untested: {at.exception}"
    at.segmented_control(key="table_view_mode").set_value("all_muts").run()
    assert not at.exception, f"Error switching table_view_mode to all_muts in virtual mode: {at.exception}"








