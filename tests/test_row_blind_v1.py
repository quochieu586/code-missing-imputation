"""Row-blind attention v1 tests (separate from baseline contract tests)."""
import builtins
from dataclasses import replace
import numpy as np
import pytest

from longitudinal_impute.data import Dataset
from longitudinal_impute.errors import BaselineInputError, InsufficientDataError, NumericalError
from longitudinal_impute.main_model import (
    ROW_BLIND_V1_CACHE_VERSION,
    build_ratio_cache,
    clr_features,
    compute_ratios_from_full_z,
    prepare_row_blind_view,
    support_diagnostics,
    validate_ratio_cache,
)


def make_v1_data():
    # 3 targets (a, b, c) + Other; two entities: e1 (3 visits), e2 (2 visits), e3 (1 visit).
    counts = np.array([
        [20., 30., 10.],      # e1 t=1: 3 positives -> r=0 (a)
        [0., 25., 15.],       # e1 t=2: 2 positives (b, c), a=0 -> r=1 (b)
        [15., np.nan, 25.],   # e1 t=3: 2 positives (a, c), b missing -> r=0 (a)
        [10., 0., 0.],        # e2 t=1: only 1 positive -> no ratio context
        [np.nan, 20., 30.],   # e2 t=2: 2 positives (b, c), a missing -> r=1 (b)
        [12., 18., 20.],      # e3 t=1: single visit entity, 3 positives
    ], dtype=np.float64)
    totals = np.array([100., 100., 100., 100., 100., 100.], dtype=np.float64)
    entities = ('e1', 'e1', 'e1', 'e2', 'e2', 'e3')
    times = ('1', '2', '3', '1', '2', '1')
    targets = ('a', 'b', 'c')
    rows = [
        {'entity': e, 'time': t, 'total': '100',
         'a': '' if np.isnan(c[0]) else str(c[0]),
         'b': '' if np.isnan(c[1]) else str(c[1]),
         'c': '' if np.isnan(c[2]) else str(c[2])}
        for e, t, c in zip(entities, times, counts)
    ]
    return Dataset(
        counts=counts,
        totals=totals,
        targets=targets,
        entities=entities,
        fields=['entity', 'time', 'total', 'a', 'b', 'c'],
        rows=rows,
        lines=list(range(2, 8)),
        times=times,
    )


# ---------------------------------------------------------------------------
# Phase 1: Data, scrubbing, O/M/P/y freezing, underflow, immutable ratio cache
# ---------------------------------------------------------------------------


def test_p1_scrubs_hidden_truth_before_preprocessing_and_freezes_masks():
    data = make_v1_data()
    hidden = np.zeros_like(data.counts, dtype=bool)
    hidden[0, 2] = True  # hide (e1, t=1, c=10)

    rb1 = prepare_row_blind_view(data, hidden)
    assert rb1 is not None
    # H scrubbed from both numeric counts and CSV text
    assert np.isnan(rb1.view.data.counts[0, 2])
    assert rb1.view.data.rows[0]['c'] == ''
    assert not rb1.observed_targets[0, 2]
    assert rb1.missing_targets[0, 2]
    assert not rb1.positive_support[0, 2]
    assert np.isnan(rb1.labels[0, 2])

    # Perturb hidden truth in numeric and CSV fields -> identical view and cache
    perturbed = replace(data, counts=data.counts.copy(), rows=[dict(r) for r in data.rows])
    perturbed.counts[0, 2] = 45.0
    perturbed.rows[0]['c'] = '45.0'
    rb2 = prepare_row_blind_view(perturbed, hidden)

    np.testing.assert_array_equal(rb1.view.counts, rb2.view.counts)
    np.testing.assert_array_equal(rb1.observed_targets, rb2.observed_targets)
    np.testing.assert_array_equal(rb1.missing_targets, rb2.missing_targets)
    np.testing.assert_array_equal(rb1.positive_support, rb2.positive_support)
    np.testing.assert_array_equal(rb1.labels, rb2.labels)
    np.testing.assert_array_equal(rb1.cache.ratios, rb2.cache.ratios)
    np.testing.assert_array_equal(rb1.cache.support, rb2.cache.support)
    np.testing.assert_array_equal(rb1.cache.reference, rb2.cache.reference)
    assert rb1.cache.case_key == rb2.cache.case_key

    # Arrays are frozen read-only
    for arr in (rb1.observed_targets, rb1.missing_targets, rb1.positive_support, rb1.labels,
                rb1.cache.ratios, rb1.cache.support, rb1.cache.reference, rb1.cache.row_has_context):
        with pytest.raises(ValueError):
            arr[...] = 0


def test_p1_ratios_match_exact_logratios_and_exclude_zero_missing_other_and_lt2():
    data = make_v1_data()
    rb = prepare_row_blind_view(data)
    cache = rb.cache

    # Row 0: a=20, b=30, c=10 -> r=0, all 3 in support
    assert cache.row_has_context[0] and cache.reference[0] == 0
    np.testing.assert_array_equal(cache.support[0], [True, True, True])
    assert cache.ratios[0, 0] == 0.0
    np.testing.assert_allclose(cache.ratios[0, 1], np.log(30.0 / 20.0), atol=1e-12, rtol=0)
    np.testing.assert_allclose(cache.ratios[0, 2], np.log(10.0 / 20.0), atol=1e-12, rtol=0)

    # Row 1: a=0 (observed zero!), b=25, c=15 -> a is in O with y=0, NOT in P/support; r=1
    assert rb.observed_targets[1, 0] and rb.labels[1, 0] == 0.0
    assert not rb.positive_support[1, 0] and not cache.support[1, 0]
    assert cache.row_has_context[1] and cache.reference[1] == 1
    assert cache.ratios[1, 0] == 0.0
    assert cache.ratios[1, 1] == 0.0
    np.testing.assert_allclose(cache.ratios[1, 2], np.log(15.0 / 25.0), atol=1e-12, rtol=0)

    # Row 2: a=15, b=NaN (completed by Tsagris!), c=25 -> b must NOT become endpoint; r=0
    assert rb.view.counts[2, 1] >= 0.0 and np.isfinite(rb.view.counts[2, 1])
    assert not cache.support[2, 1]
    assert cache.reference[2] == 0
    np.testing.assert_allclose(cache.ratios[2, 2], np.log(25.0 / 15.0), atol=1e-12, rtol=0)

    # Row 3: only 1 positive observed (a=10, b=0, c=0) -> NO ratio context
    assert not cache.row_has_context[3]
    assert cache.reference[3] == -1
    np.testing.assert_array_equal(cache.support[3], [False, False, False])
    np.testing.assert_array_equal(cache.ratios[3], [0.0, 0.0, 0.0])

    # Other is never a ratio column (ratios shape is N x D, not N x (D+1))
    assert cache.ratios.shape == data.counts.shape
    assert cache.ratios.dtype == np.float64

    # Changing completion X on M does NOT change recomputed ratios beyond float64 roundoff (atol=1e-12)
    alt_counts = rb.view.counts.copy()
    alt_counts[2, 1] = 55.0  # valid within residual 100 - (15+25) = 60
    alt_counts[4, 0] = 45.0  # valid within residual 100 - (20+30) = 50
    z_alt = clr_features(rb.view, alt_counts)
    alt_ratios, alt_support, alt_ref, alt_has = compute_ratios_from_full_z(z_alt, rb.positive_support)
    np.testing.assert_array_equal(alt_support, cache.support)
    np.testing.assert_array_equal(alt_ref, cache.reference)
    np.testing.assert_array_equal(alt_has, cache.row_has_context)
    np.testing.assert_allclose(alt_ratios, cache.ratios, atol=1e-12, rtol=0)


def test_p1_positive_proportion_underflow_fails_before_initializer():
    # 1e-300 / 1e300 == 0.0 in float64 despite raw_count > 0
    counts = np.array([
        [1e-300, 1e299, 1e299],
        [1e299, np.nan, 1e299],
    ], dtype=np.float64)
    totals = np.array([1e300, 1e300], dtype=np.float64)
    data = Dataset(counts, totals, ('a', 'b', 'c'), ('e1', 'e1'), [], [{}, {}], [2, 3], times=('1', '2'))
    with pytest.raises(NumericalError, match='positive_proportion_underflow') as exc_info:
        prepare_row_blind_view(data)
    assert exc_info.value.context['reason'] == 'positive_proportion_underflow'
    assert exc_info.value.context['row'] == 0
    assert exc_info.value.context['feature'] == 0


def test_p1_no_missing_no_observed_no_donor_and_no_torch_import(monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == 'torch' or name.startswith('torch.'):
            raise AssertionError('prepare_row_blind_view must not import torch')
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', guarded)

    # Complete data -> M empty -> None
    data = make_v1_data()
    full_counts = np.where(np.isnan(data.counts), 5.0, data.counts)
    assert prepare_row_blind_view(replace(data, counts=full_counts)) is None

    # All missing -> O empty -> InsufficientDataError
    all_nan = np.full_like(data.counts, np.nan)
    with pytest.raises(InsufficientDataError, match='insufficient_observed_labels'):
        prepare_row_blind_view(replace(data, counts=all_nan))

    # No complete donor -> BaselineError from Tsagris
    no_donor = data.counts.copy()
    no_donor[:, 2] = np.nan
    with pytest.raises(ValueError, match='complete donor'):
        prepare_row_blind_view(replace(data, counts=no_donor))


def test_p1_cache_invalidation_on_raw_h_order_totals_and_cross_case_rejection():
    data = make_v1_data()
    rb_native = prepare_row_blind_view(data)
    validate_ratio_cache(rb_native.view, rb_native.cache)

    # 1) Masked run must NOT accept native cache
    hidden = np.zeros_like(data.counts, dtype=bool)
    hidden[0, 1] = True
    rb_masked = prepare_row_blind_view(data, hidden)
    assert rb_masked.cache.case_key != rb_native.cache.case_key
    with pytest.raises(BaselineInputError, match='case_key'):
        validate_ratio_cache(rb_masked.view, rb_native.cache)

    # 2) Changing a raw visible value invalidates cache
    changed_raw = replace(data, counts=data.counts.copy())
    changed_raw.counts[0, 1] = 35.0
    rb_changed = prepare_row_blind_view(changed_raw)
    assert rb_changed.cache.case_key != rb_native.cache.case_key
    with pytest.raises(BaselineInputError, match='case_key'):
        validate_ratio_cache(rb_changed.view, rb_native.cache)

    # 3) Changing row order invalidates cache
    order = [5, 4, 3, 2, 1, 0]
    reordered = replace(
        data,
        counts=data.counts[order],
        totals=data.totals[order],
        entities=tuple(data.entities[i] for i in order),
        times=tuple(data.times[i] for i in order),
        rows=[data.rows[i] for i in order],
    )
    rb_reordered = prepare_row_blind_view(reordered)
    assert rb_reordered.cache.case_key != rb_native.cache.case_key
    with pytest.raises(BaselineInputError, match='case_key'):
        validate_ratio_cache(rb_reordered.view, rb_native.cache)

    # 4) Changing target order invalidates cache
    col_order = [2, 1, 0]
    reordered_cols = replace(
        data,
        counts=data.counts[:, col_order],
        targets=tuple(data.targets[j] for j in col_order),
    )
    rb_cols = prepare_row_blind_view(reordered_cols)
    assert rb_cols.cache.case_key != rb_native.cache.case_key
    with pytest.raises(BaselineInputError, match='case_key'):
        validate_ratio_cache(rb_cols.view, rb_native.cache)

    # 5) Changing totals invalidates cache (both when delta changes and when delta stays same)
    changed_totals = replace(data, totals=data.totals * 2.0)
    rb_totals = prepare_row_blind_view(changed_totals)
    assert rb_totals.cache.case_key != rb_native.cache.case_key
    with pytest.raises(BaselineInputError, match='delta|case_key'):
        validate_ratio_cache(rb_totals.view, rb_native.cache)
    same_delta_totals = data.totals.copy()
    same_delta_totals[5] = 105.0  # row 5 min prop 12/105 > 10/100, so delta unchanged
    rb_same_delta = prepare_row_blind_view(replace(data, totals=same_delta_totals))
    assert rb_same_delta.view.delta == rb_native.view.delta
    assert rb_same_delta.cache.case_key != rb_native.cache.case_key
    with pytest.raises(BaselineInputError, match='case_key'):
        validate_ratio_cache(rb_same_delta.view, rb_native.cache)

    # 6) Version mismatch rejected
    bad_ver = replace(rb_native.cache, version='old_v0')
    with pytest.raises(BaselineInputError, match='version'):
        validate_ratio_cache(rb_native.view, bad_ver)
    assert rb_native.cache.version == ROW_BLIND_V1_CACHE_VERSION


def test_p1_compute_ratios_rejects_float32_z():
    data = make_v1_data()
    rb = prepare_row_blind_view(data)
    z32 = clr_features(rb.view).astype(np.float32)
    with pytest.raises(BaselineInputError, match='float64'):
        compute_ratios_from_full_z(z32, rb.positive_support)


def test_p1_support_diagnostics_counts_sparse_rows_and_null_only_queries():
    data = make_v1_data()
    rb = prepare_row_blind_view(data)
    diag = support_diagnostics(rb.view.data, rb.cache)
    # 6 rows total: rows 0, 1, 2, 4, 5 have >=2 positives (5 rows); row 3 has 1 positive.
    assert diag['total_rows'] == 6
    assert diag['rows_with_ge2_positives'] == 5
    # Entity e3 (single visit): all 3 target queries are null-only.
    # Entity e2 (2 visits): row 3 has no support; row 4 has support on b,c (not a).
    #   -> row 3 queries: a -> null-only (0 other), b -> row 4, c -> row 4. (1 null-only)
    #   -> row 4 queries: a -> null-only, b -> null-only (row 3 unsupported), c -> null-only. (3 null-only)
    # Entity e1 (3 visits):
    #   support col counts: a=[T,F,T]=2, b=[T,T,F]=2, c=[T,T,T]=3 -> every query has >=1 other visit! (0 null-only)
    # Total null-only target queries = 3 (e3) + 4 (e2) + 0 (e1) = 7 out of 18.
    assert diag['total_target_queries'] == 18
    assert diag['null_only_target_queries'] == 7
    # Including Other (+6 always null-only): 13 out of 24.
    assert diag['total_all_queries'] == 24
    assert diag['null_only_all_queries'] == 13
    assert diag['entity_visit_counts']['single_visit_entities'] == 1
    assert diag['entity_visit_counts']['num_entities'] == 3


# ---------------------------------------------------------------------------
# Phase 2: Row-blind temporal cross-attention network, barrier & edge cases
# ---------------------------------------------------------------------------


def _eval_row_blind(net, rb, counts=None):
    import torch
    from longitudinal_impute.main_model import _row_blind_network_inputs, unpack_sequences
    tensors, rc, indices, _ = _row_blind_network_inputs(net, rb, counts=counts)
    z_full, obs, times, valid = tensors
    z_before = z_full.clone()
    net.eval()
    with torch.no_grad():
        props, logits = net(z_full, obs, times, valid, ratio_cache=rc, return_logits=True)
    # Full-Z API contract: input tensor must never be overwritten in place.
    assert torch.equal(z_full, z_before)
    assert z_full.dtype == torch.float64
    return (
        unpack_sequences(props.cpu().numpy(), indices),
        unpack_sequences(logits.cpu().numpy(), indices),
    )


def test_p2_perturb_row_t_and_rebuild_cache_keeps_row_t_logits_and_proposals_invariant():
    torch = pytest.importorskip('torch')
    from longitudinal_impute.network import RowBlindCompositionNet

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(42)
        net = RowBlindCompositionNet(4, channels=8, heads=2)
        base = make_v1_data()
        rb_base = prepare_row_blind_view(base)
        base_props, base_logits = _eval_row_blind(net, rb_base)

        # Target row t = 0 (entity e1, t=1): perturb positive values, Other, delta, and zero-status,
        # REBUILDING Tsagris + CLR + RatioContextCache from scratch each time.
        perturbations = [
            np.array([5.0, 50.0, 40.0]),   # large shift in all 3 targets + Other + delta (5/100 < 10/100)
            np.array([0.0, 10.0, 10.0]),   # flip target a to 0 -> changes P[0] and reference r(0) from 0 to 1
            np.array([70.0, 0.0, 0.0]),    # reduce row 0 to <2 positives -> row 0 loses context completely
            np.array([0.0, 0.0, 0.0]),     # all observed zeros at row 0
        ]
        for new_row0 in perturbations:
            mod = replace(base, counts=base.counts.copy(), rows=[dict(r) for r in base.rows])
            mod.counts[0] = new_row0
            for j, name in enumerate(mod.targets):
                mod.rows[0][name] = str(new_row0[j])
            rb_mod = prepare_row_blind_view(mod)
            # Verify ratios on all OTHER rows s != 0 match within float64 tolerance (atol=1e-12, rtol=0)
            np.testing.assert_allclose(rb_mod.cache.ratios[1:], rb_base.cache.ratios[1:], atol=1e-12, rtol=0)
            mod_props, mod_logits = _eval_row_blind(net, rb_mod)
            # Every logit and proposal of row 0 (including Other) must remain invariant within 1e-6
            np.testing.assert_allclose(mod_logits[0], base_logits[0], atol=1e-6, rtol=0)
            np.testing.assert_allclose(mod_props[0], base_props[0], atol=1e-6, rtol=0)

        # Also test multiple arbitrary valid completions on M with full-Z recomputed
        alt_counts = rb_base.view.counts.copy()
        alt_counts[2, 1] = 59.0
        alt_counts[4, 0] = 49.0
        alt_props, alt_logits = _eval_row_blind(net, rb_base, counts=alt_counts)
        np.testing.assert_allclose(alt_logits, base_logits, atol=1e-6, rtol=0)
        np.testing.assert_allclose(alt_props, base_props, atol=1e-6, rtol=0)
    finally:
        torch.set_num_threads(old_threads)


def test_p2_perturb_allowed_source_row_changes_prediction_and_gradients_respect_barrier():
    torch = pytest.importorskip('torch')
    from longitudinal_impute.network import RowBlindCompositionNet
    from longitudinal_impute.main_model import _row_blind_network_inputs

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(7)
        net = RowBlindCompositionNet(4, channels=8, heads=2)
        base = make_v1_data()
        rb_base = prepare_row_blind_view(base)
        base_props, base_logits = _eval_row_blind(net, rb_base)

        # Perturb an ALLOWED source row s=1 of entity e1 (t=2), rebuilding cache -> row 0 (t=1) MUST change
        mod = replace(base, counts=base.counts.copy(), rows=[dict(r) for r in base.rows])
        mod.counts[1] = np.array([0.0, 2.0, 90.0])  # drastic change in log(c/b) at s=1
        rb_mod = prepare_row_blind_view(mod)
        mod_props, mod_logits = _eval_row_blind(net, rb_mod)
        assert np.max(np.abs(mod_logits[0] - base_logits[0])) > 1e-4
        assert np.max(np.abs(mod_props[0] - base_props[0])) > 1e-5
        # Entity e2 and e3 must be completely unaffected by entity e1 change
        np.testing.assert_allclose(mod_logits[3:], base_logits[3:], atol=1e-6, rtol=0)

        # Autograd barrier check on entity 0 (e1), visit t=0:
        #   - zero gradient wrt z_full
        #   - exact zero gradient wrt ratios at s == t (visit 0)
        #   - nonzero gradient wrt ratios at allowed s != t (visits 1, 2)
        tensors, rc, _, _ = _row_blind_network_inputs(net, rb_base)
        z_full, obs, times, valid = tensors
        z_full = z_full.detach().requires_grad_(True)
        ratios = rc['ratios'].detach().requires_grad_(True)
        rc_grad = {'ratios': ratios, 'support': rc['support'], 'reference': rc['reference']}
        net.train()
        _, logits = net(z_full, obs, times, valid, ratio_cache=rc_grad, return_logits=True)
        (logits[0, 0] * torch.tensor([1.0, -2.0, 0.5, 1.5])).sum().backward()
        assert z_full.grad is None or float(z_full.grad.abs().max()) == 0.0
        assert float(ratios.grad[0, 0].abs().max()) == 0.0  # s == t strictly blocked
        assert float(ratios.grad[0, 1:].abs().max()) > 1e-6  # s != t flows cleanly
        assert float(ratios.grad[1:].abs().max()) == 0.0  # other entities blocked
    finally:
        torch.set_num_threads(old_threads)


def test_p2_edge_cases_single_visit_all_zero_nan_padding_and_checkpoint_rejection():
    torch = pytest.importorskip('torch')
    from longitudinal_impute.network import CompositionNet, RowBlindCompositionNet

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(11)
        net = RowBlindCompositionNet(4, channels=8, heads=2).eval()

        # Single visit + all-zero support (no row has >=2 positives) + NaN padding
        z = torch.randn(2, 2, 4, dtype=torch.float64)
        obs = torch.ones(2, 2, 4, dtype=torch.bool)
        times = torch.tensor([[0.0, 5.0], [1.0, 0.0]], dtype=torch.float32)
        valid = torch.tensor([[True, True], [True, False]])
        rc = {
            'ratios': torch.zeros(2, 2, 3, dtype=torch.float64),
            'support': torch.zeros(2, 2, 3, dtype=torch.bool),
            'reference': torch.full((2, 2), -1, dtype=torch.long),
        }
        with torch.no_grad():
            expected, expected_logits = net(z, obs, times, valid, ratio_cache=rc, return_logits=True)
            assert torch.isfinite(expected).all() and torch.isfinite(expected_logits).all()
            torch.testing.assert_close(expected[valid].sum(dim=-1), torch.ones(valid.sum()))
            assert (expected[~valid] == 0.0).all()

            # Put NaNs in padded z, padded times, and unsupported/padded ratios -> output identical!
            z_nan = z.clone()
            z_nan[~valid] = float('nan')
            times_nan = times.clone()
            times_nan[~valid] = float('nan')
            rc_nan = {
                'ratios': torch.full((2, 2, 3), float('nan'), dtype=torch.float64),
                'support': rc['support'].clone(),
                'reference': rc['reference'].clone(),
            }
            actual, actual_logits = net(z_nan, obs, times_nan, valid, ratio_cache=rc_nan, return_logits=True)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            torch.testing.assert_close(actual_logits, expected_logits, atol=0, rtol=0)

        # Reject loading old CompositionNet weights as RowBlindCompositionNet (and vice versa)
        old_net = CompositionNet(4, channels=8, heads=2)
        with pytest.raises(RuntimeError):
            net.load_state_dict(old_net.state_dict(), strict=True)
        with pytest.raises(RuntimeError):
            old_net.load_state_dict(net.state_dict(), strict=True)
    finally:
        torch.set_num_threads(old_threads)


def test_p2_counterexample_per_target_blind_logits_leak_through_shared_softmax():
    """Design doc section 8 check 4: per-target exclusion leaks via the shared softmax denominator."""
    torch = pytest.importorskip('torch')

    def naive_per_target_blind_softmax(x):
        # Logit 0 excludes x[0] (reads only x[1]); logit 1 excludes x[1] (reads only x[0]).
        l0 = 2.0 * x[1]
        l1 = 2.0 * x[0]
        l_other = torch.tensor(0.0, dtype=x.dtype)
        return torch.stack((l0, l1, l_other)).softmax(dim=-1)

    x_a = torch.tensor([0.1, 0.4], dtype=torch.float64)
    x_b = torch.tensor([2.5, 0.4], dtype=torch.float64)  # only x[0] changed!
    p_a = naive_per_target_blind_softmax(x_a)
    p_b = naive_per_target_blind_softmax(x_b)
    # Despite logit 0 not reading x[0], softmax probability p[0] leaks x[0] through the denominator!
    assert abs(float(p_a[0] - p_b[0])) > 0.1


# ---------------------------------------------------------------------------
# Phase 3: Loss, thresholds (E_obs & Delta), single continuous Adam, caps,
# confirmation_only, failures, instrumentation
# ---------------------------------------------------------------------------


def test_p3_large_single_observed_error_with_tiny_mse_blocks_obs_ok(monkeypatch):
    torch = pytest.importorskip('torch')
    from longitudinal_impute import main_model
    from longitudinal_impute.network import RowBlindCompositionNet

    # Create 20 rows x 3 targets (59 observed cells, 1 missing cell) so 1 error of 0.01 has tiny MSE (~1.7e-6)
    counts = np.tile(np.array([[20., 30., 10.]]), (20, 1))
    counts[0, 2] = np.nan
    totals = np.full(20, 100., dtype=np.float64)
    entities = tuple(f'e{i // 2}' for i in range(20))
    times = tuple(str((i % 2) + 1) for i in range(20))
    rows = [{'a': str(c[0]), 'b': str(c[1]), 'c': '' if np.isnan(c[2]) else str(c[2])} for c in counts]
    data = Dataset(counts, totals, ('a', 'b', 'c'), entities, ['a', 'b', 'c'], rows, list(range(2, 22)), times=times)
    rb = prepare_row_blind_view(data)

    # Exact target proportions everywhere except ONE observed cell (row 1, col 0) off by +0.01
    fake_props = np.tile(np.array([[0.20, 0.30, 0.10, 0.40]]), (20, 1))
    fake_props[1, 0] = 0.21
    fake_props[1, 3] = 0.39
    mse = float(np.mean((fake_props[:, :-1][rb.observed_targets] - rb.labels[rb.observed_targets]) ** 2))
    assert mse < 1e-5  # tiny MSE (< 1e-4), yet max abs error is 0.01!

    monkeypatch.setattr(
        main_model,
        'predict_row_blind_proposals',
        lambda net, rb_view, counts=None, batch_size=8: (fake_props.copy(), 0.0, 0.0),
    )
    net = RowBlindCompositionNet(4, channels=8, heads=2)
    x_cand, e_obs, delta_m, obs_ok, missing_ok, converged, _, _, _ = main_model._evaluate_row_blind_snapshot(
        net, rb, rb.view.counts, obs_tol=1e-4, missing_tol=1e-4
    )
    # R2 restores observed cells exactly to 0 error, but E_obs was measured BEFORE restore!
    np.testing.assert_array_equal(x_cand[rb.observed_targets], rb.view.data.counts[rb.observed_targets])
    assert e_obs == pytest.approx(0.01, abs=1e-12)
    assert obs_ok is False
    assert converged is False


def test_p3_zero_update_and_confirmation_only_and_nonstable_confirmation(monkeypatch):
    torch = pytest.importorskip('torch')
    from longitudinal_impute import main_model
    from longitudinal_impute.network import RowBlindCompositionNet

    data = make_v1_data()
    rb = prepare_row_blind_view(data)

    # 1) Zero-update return: initial evaluation already satisfies both E_obs <= obs_tol and Delta <= missing_tol
    true_props = np.column_stack((
        rb.view.counts / rb.view.data.totals[:, None],
        (rb.view.data.totals - rb.view.counts.sum(axis=1)) / rb.view.data.totals,
    ))
    monkeypatch.setattr(
        main_model,
        'predict_row_blind_proposals',
        lambda net, rb_view, counts=None, batch_size=8: (true_props.copy(), 0.0, 0.0),
    )
    net = RowBlindCompositionNet(4, channels=8, heads=2)
    completed, info, _ = main_model.fit_row_blind_v1(net, rb, max_epochs=5, obs_tol=1e-4, missing_tol=1e-4)
    assert info['steps'] == 0 and info['epochs'] == 0.0 and info['full_evaluations'] == 1
    assert info['history'][0]['loss'] is None
    assert info['converged'] is True and info['termination_reason'] == 'both_tolerances'
    assert info['confirmation_only'] is False
    np.testing.assert_allclose(completed, rb.view.counts, atol=1e-12)

    # 2) Confirmation-only (obs_ok True, missing_ok False at initial eval -> 1 frozen confirmation -> Delta=0 -> converged)
    rb2 = prepare_row_blind_view(data)
    shifted_props = true_props.copy()
    # Change missing cell proposal at row 2 col 1 (a=15, c=25, residual=60) so X_candidate differs from X_init
    shifted_props[2, 1] = 0.50
    shifted_props[2, 3] = 0.10
    monkeypatch.setattr(
        main_model,
        'predict_row_blind_proposals',
        lambda net, rb_view, counts=None, batch_size=8: (shifted_props.copy(), 0.0, 0.0),
    )
    completed2, info2, _ = main_model.fit_row_blind_v1(net, rb2, max_epochs=5, obs_tol=1e-4, missing_tol=1e-4)
    assert info2['steps'] == 0 and info2['full_evaluations'] == 2
    assert info2['confirmation_only'] is True
    assert info2['history'][-1]['confirmation_only'] is True
    assert info2['history'][-1]['loss'] is None
    assert info2['history'][-1]['delta_missing'] == 0.0
    assert info2['converged'] is True and info2['termination_reason'] == 'both_tolerances'

    # 3) Confirmation not stable (simulated drift on confirmation pass -> stops after 1 pass, no infinite loop!)
    rb3 = prepare_row_blind_view(data)
    call_count = {'n': 0}

    def drifting_proposals(net_, rb_view_, counts=None, batch_size=8):
        call_count['n'] += 1
        p = shifted_props.copy()
        p[2, 1] = 0.50 if call_count['n'] == 1 else 0.10
        p[2, 3] = 0.10 if call_count['n'] == 1 else 0.50
        return p, 0.0, 0.0

    monkeypatch.setattr(main_model, 'predict_row_blind_proposals', drifting_proposals)
    _, info3, _ = main_model.fit_row_blind_v1(net, rb3, max_epochs=5, obs_tol=1e-4, missing_tol=1e-4)
    assert call_count['n'] == 2  # initial eval + exactly ONE confirmation pass
    assert info3['steps'] == 0
    assert info3['output_status'] == 'completed'
    assert info3['converged'] is False
    assert info3['confirmation_only'] is True
    assert info3['termination_reason'] == 'confirmation_not_stable'


def test_p3_single_continuous_adam_epoch_cap_and_mid_epoch_update_cap(monkeypatch):
    torch = pytest.importorskip('torch')
    from longitudinal_impute.data import check_completed
    from longitudinal_impute.main_model import RowBlindV1Model

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        data = make_v1_data()  # 3 entities (e1, e2, e3), all with observed labels

        # Spy on Adam construction to prove Adam is constructed ONCE and never reset across epochs
        adam_instances = []
        real_adam = torch.optim.Adam

        def spy_adam(*args, **kwargs):
            opt = real_adam(*args, **kwargs)
            adam_instances.append(opt)
            return opt

        monkeypatch.setattr(torch.optim, 'Adam', spy_adam)

        # Case A: epoch_cap (batch_size=2 -> 2 batches/epoch; max_epochs=3 -> 6 steps total)
        model_a = RowBlindV1Model(
            channels=8, heads=2, max_epochs=3, batch_size=2,
            learning_rate=1e-3, obs_tol=0.0, missing_tol=0.0, seed=0, metadata=False,
        )
        completed_a = model_a.impute(data)
        check_completed(data, completed_a, np.zeros_like(data.counts, dtype=bool))
        assert len(adam_instances) == 1
        assert model_a.optimizer_ is adam_instances[0]
        # Verify Adam internal step counter equals exact total steps (6) and was NOT reset per epoch!
        first_param = next(iter(model_a.network_.parameters()))
        assert int(model_a.optimizer_.state[first_param]['step'].item()) == 6
        assert model_a.info_['steps'] == 6
        assert model_a.info_['epochs'] == 3.0
        assert model_a.info_['full_evaluations'] == 4  # initial + 3 epochs
        assert model_a.info_['output_status'] == 'completed'
        assert model_a.info_['converged'] is False
        assert model_a.info_['termination_reason'] == 'epoch_cap'
        assert model_a.info_['observed_labels'] == int(np.isfinite(data.counts).sum())
        assert model_a.info_['missing_cells'] == int(np.isnan(data.counts).sum())
        assert model_a.info_['parameter_count'] > 0
        for k in ('initialize_seconds', 'cache_seconds', 'full_z_seconds',
                  'train_seconds', 'evaluate_seconds', 'restore_seconds', 'total_seconds'):
            assert k in model_a.info_['timings'] and model_a.info_['timings'][k] >= 0.0

        # Case B: mid-epoch update_cap (batch_size=1 -> 3 batches/epoch; max_updates=4 -> 1 full + 1/3 epoch)
        adam_instances.clear()
        model_b = RowBlindV1Model(
            channels=8, heads=2, max_epochs=5, max_updates=4, batch_size=1,
            learning_rate=1e-3, obs_tol=0.0, missing_tol=0.0, seed=0, metadata=False,
        )
        completed_b = model_b.impute(data)
        check_completed(data, completed_b, np.zeros_like(data.counts, dtype=bool))
        assert len(adam_instances) == 1
        assert model_b.info_['steps'] == 4
        assert model_b.info_['epochs'] == pytest.approx(1.0 + 1.0 / 3.0)
        assert model_b.info_['history'][-1]['partial_epoch'] is True
        assert model_b.info_['full_evaluations'] == 3  # initial + epoch 1 + partial epoch 2
        assert model_b.info_['output_status'] == 'completed'
        assert model_b.info_['converged'] is False
        assert model_b.info_['termination_reason'] == 'update_cap'
    finally:
        torch.set_num_threads(old_threads)


def test_p3_numerical_failure_free_weight_underflow_residual_zero_and_config_guards(monkeypatch):
    torch = pytest.importorskip('torch')
    from longitudinal_impute import main_model
    from longitudinal_impute.data import check_completed
    from longitudinal_impute.main_model import RowBlindV1Model

    # Config rejects metadata_location=True
    with pytest.raises(BaselineInputError, match='metadata_location'):
        RowBlindV1Model(metadata_location=True)

    # Complete data fast path skips torch
    data = make_v1_data()
    complete = replace(data, counts=np.where(np.isnan(data.counts), 5.0, data.counts))
    original = builtins.__import__

    def no_torch(name, *args, **kwargs):
        if name == 'torch' or name.startswith('torch.'):
            raise AssertionError('no_missing must not import torch')
        return original(name, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(builtins, '__import__', no_torch)
        mdl = RowBlindV1Model(metadata=False)
        out = mdl.impute(complete)
        np.testing.assert_array_equal(out, complete.counts)
        assert mdl.info_['termination_reason'] == 'no_missing'
        assert mdl.info_['converged'] is None
        assert mdl.info_['output_status'] == 'completed'
        assert mdl.network_ is None

    # Residual zero row: restore_counts sets missing cell to exact 0.0 without error
    zero_res = replace(data, counts=data.counts.copy())
    zero_res.counts[2] = np.array([40.0, np.nan, 60.0])  # sum == total (100) -> residual == 0
    mdl_zr = RowBlindV1Model(channels=8, heads=2, max_epochs=1, batch_size=2, metadata=False, seed=0)
    out_zr = mdl_zr.impute(zero_res)
    check_completed(zero_res, out_zr, np.zeros_like(zero_res.counts, dtype=bool))
    assert out_zr[2, 1] == 0.0

    # Free-weight underflow (proposals on missing + Other == 0 with positive residual) must FAIL, not fallback
    bad_props = np.full((len(data.counts), 4), 0.25)
    bad_props[2, 1] = 0.0  # missing target b
    bad_props[2, 3] = 0.0  # Other
    with monkeypatch.context() as m:
        m.setattr(
            main_model,
            'predict_row_blind_proposals',
            lambda net, rb_view, counts=None, batch_size=8: (bad_props.copy(), 0.0, 0.0),
        )
        mdl_fail = RowBlindV1Model(channels=8, heads=2, max_epochs=1, batch_size=2, metadata=False, seed=0)
        with pytest.raises(NumericalError, match='no proposed mass'):
            mdl_fail.impute(data)
        assert mdl_fail.info_['output_status'] == 'failed'
        assert mdl_fail.info_['termination_reason'] == 'failed'
        assert mdl_fail.network_ is None

    # Non-finite loss must FAIL cleanly
    with monkeypatch.context() as m:
        m.setattr(
            main_model,
            'observed_proposal_loss',
            lambda *a, **k: torch.tensor(float('nan'), dtype=torch.float64, requires_grad=True),
        )
        mdl_nan = RowBlindV1Model(channels=8, heads=2, max_epochs=1, batch_size=2, metadata=False, seed=0)
        with pytest.raises(NumericalError, match='non-finite loss'):
            mdl_nan.impute(data)
        assert mdl_nan.info_['output_status'] == 'failed'
        assert mdl_nan.info_['termination_reason'] == 'failed'
        assert mdl_nan.network_ is None


def test_p3_hidden_truth_isolation_during_full_fit():
    torch = pytest.importorskip('torch')
    from longitudinal_impute.main_model import RowBlindV1Model

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        data = make_v1_data()
        hidden = np.zeros_like(data.counts, dtype=bool)
        hidden[0, 2] = True
        m1 = RowBlindV1Model(channels=8, heads=2, max_epochs=2, batch_size=2, seed=3, metadata=False)
        out1 = m1.impute(data, hidden)
        w1 = [p.detach().clone() for p in m1.network_.parameters()]

        changed = replace(data, counts=data.counts.copy(), rows=[dict(r) for r in data.rows])
        changed.counts[0, 2] = 45.0
        changed.rows[0]['c'] = '45.0'
        m2 = RowBlindV1Model(channels=8, heads=2, max_epochs=2, batch_size=2, seed=3, metadata=False)
        out2 = m2.impute(changed, hidden)
        np.testing.assert_array_equal(out1, out2)
        for a, b in zip(w1, m2.network_.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert m1.info_['cache_key'] == m2.info_['cache_key']
        assert m1.info_['e_obs'] == m2.info_['e_obs']
        assert m1.info_['delta_missing'] == m2.info_['delta_missing']
    finally:
        torch.set_num_threads(old_threads)


# ---------------------------------------------------------------------------
# Phase 4: Integration (run.py dispatch, history paths, init/refine, replay,
# Q-payload rejection, code_hashes)
# ---------------------------------------------------------------------------


RB_V1_CFG = (
    '[row_blind_v1]\n'
    'metadata=false\n'
    'channels=8\n'
    'heads=2\n'
    'max_epochs=2\n'
    'batch_size=2\n'
    'obs_tol=0.0\n'
    'missing_tol=0.0\n'
    'seed=0\n'
)


def test_p4_cli_side_by_side_main_row_blind_tsagris_and_model_keyed_history(tmp_path):
    torch = pytest.importorskip('torch')
    import json
    from longitudinal_impute import run
    from longitudinal_impute.main_model import ROW_BLIND_V1_CONFIG_VERSION, ROW_BLIND_V1_METHOD
    from test_run import COVID_SCHEMA, FIXTURES, call

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        models_toml = (
            '[tsagris]\n'
            '[main]\nmetadata=false\nchannels=8\nheads=2\nouter_iters=1\nepochs_per_iter=1\nbatch_size=2\nseed=0\n'
            + RB_V1_CFG
            + '[rb_alias]\nmodel="row_blind_v1"\nmetadata=false\nchannels=8\nheads=2\nmax_epochs=1\nbatch_size=2\nseed=0\n'
        )
        code, out = call(
            tmp_path, FIXTURES / 'covid_small.csv', COVID_SCHEMA, models_toml,
            '--mask', 'random_cell', '--mask-rate', '.1', '--seeds', '7',
        )
        assert code == 0
        detail = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
        assert set(detail['native']) == {'tsagris', 'main', 'row_blind_v1', 'rb_alias'}
        assert all(r['status'] == 'ok' and r['space'] == '18_with_other' for r in detail['rows'])

        # Separate model-keyed history paths with no collision
        for rel in (
            'main/native/history.csv',
            'main/random_cell_seed7/history.csv',
            'row_blind_v1/native/history.csv',
            'row_blind_v1/random_cell_seed7/history.csv',
            'rb_alias/native/history.csv',
            'rb_alias/random_cell_seed7/history.csv',
        ):
            assert (out / rel).is_file(), f'missing history file {rel}'
        rb_hist_text = (out / 'row_blind_v1/random_cell_seed7/history.csv').read_text(encoding='utf-8')
        assert 'e_obs' in rb_hist_text and 'delta_missing' in rb_hist_text and 'confirmation_only' in rb_hist_text
        main_hist_text = (out / 'main/random_cell_seed7/history.csv').read_text(encoding='utf-8')
        assert 'max_change_proportion' in main_hist_text

        # Capped-completed v1 run is scored while explicitly preserving converged=False & termination_reason
        rb_masked = detail['masked']['7']['models']['row_blind_v1']
        assert rb_masked['status'] == 'ok' and rb_masked['coverage'] == 1.0
        assert rb_masked['errors']['all']['mae_proportion'] is not None
        rb_info = rb_masked['info']
        assert rb_info['method'] == ROW_BLIND_V1_METHOD
        assert rb_info['config_version'] == ROW_BLIND_V1_CONFIG_VERSION
        assert rb_info['lifecycle'] == 'single_run_capped'
        assert rb_info['output_status'] == 'completed'
        assert rb_info['converged'] is False
        assert rb_info['termination_reason'] == 'epoch_cap'
        assert rb_info['steps'] > 0 and rb_info['full_evaluations'] == 3
        assert 'support_diagnostics' in rb_info and 'timings' in rb_info

        # Paired comparison includes all 4 models on seed 7
        assert detail['paired']['cases']['random_cell']['seeds_included'] == [7]
        assert set(detail['paired']['cases']['random_cell']['models']) == {'main', 'rb_alias', 'row_blind_v1', 'tsagris'}
    finally:
        torch.set_num_threads(old_threads)


def test_p4_init_refine_parity_and_replay_without_retrain_or_torch(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    import json
    from longitudinal_impute import main_model, run
    from test_run import COVID_SCHEMA, FIXTURES, write

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        schema = write(tmp_path, 'schema.toml', COVID_SCHEMA)
        models = write(tmp_path, 'models.toml', RB_V1_CFG)
        full_dir, init_dir, refine_dir, eval_dir = (
            tmp_path / name for name in ('full', 'init', 'refine', 'evaluate')
        )
        base_args = [
            '--data', str(FIXTURES / 'covid_small.csv'),
            '--schema', str(schema),
            '--models', str(models),
            '--mask', 'whole_feature', '--mask-rate', '.1', '--seeds', '7',
        ]

        # 1) Full run
        assert run.main([*base_args, '--output', str(full_dir)]) == 0

        # 2) Init stage must NOT import torch
        original_import = builtins.__import__

        def no_torch(name, *args, **kwargs):
            if name == 'torch' or name.startswith('torch.'):
                raise AssertionError('init/evaluate must not import torch')
            return original_import(name, *args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(builtins, '__import__', no_torch)
            assert run.main([*base_args, '--stage', 'init', '--output', str(init_dir)]) == 0

        init_manifest = json.loads((init_dir / 'artifacts.json').read_text(encoding='utf-8'))
        assert init_manifest['initials']['native'] == 'row_blind_v1/native/initial.npz'
        assert init_manifest['initials']['whole_feature_seed7'] == 'row_blind_v1/whole_feature_seed7/initial.npz'

        # 3) Refine stage must NOT re-run initialize (Tsagris) and must match full predictions
        with monkeypatch.context() as m:
            m.setattr(main_model, 'initialize', lambda *a, **k: (_ for _ in ()).throw(AssertionError('no re-init')))
            assert run.main(['--stage', 'refine', '--from-run', str(init_dir), '--output', str(refine_dir)]) == 0

        full_manifest = json.loads((full_dir / 'artifacts.json').read_text(encoding='utf-8'))
        refine_manifest = json.loads((refine_dir / 'artifacts.json').read_text(encoding='utf-8'))
        assert set(full_manifest['predictions']) == set(refine_manifest['predictions'])
        for key, rel in refine_manifest['predictions'].items():
            np.testing.assert_allclose(
                np.load(refine_dir / rel),
                np.load(full_dir / full_manifest['predictions'][key]),
                atol=1e-10, rtol=1e-10,
            )

        # 4) Replay (--stage evaluate) must NOT retrain, construct model, or import torch
        expected_summary = json.loads((full_dir / 'summary.json').read_text(encoding='utf-8'))
        with monkeypatch.context() as m:
            def forbid(*a, **k):
                raise AssertionError('evaluate must not construct or train models')
            m.setitem(run.EXPERIMENTAL_MODELS, 'row_blind_v1', forbid)
            m.setattr(run.RowBlindV1Model, 'impute', forbid)
            m.setattr(run, 'run_model', forbid)
            m.setattr(builtins, '__import__', no_torch)
            assert run.main(['--stage', 'evaluate', '--from-run', str(full_dir), '--output', str(eval_dir)]) == 0

        replayed_summary = json.loads((eval_dir / 'summary.json').read_text(encoding='utf-8'))
        assert replayed_summary['rows'] == expected_summary['rows']
        assert (replayed_summary['masked']['7']['models']['row_blind_v1']['errors']
                == expected_summary['masked']['7']['models']['row_blind_v1']['errors'])
        assert (eval_dir / 'row_blind_v1/native/history.csv').is_file()
    finally:
        torch.set_num_threads(old_threads)


def test_p4_payload_rejection_q_payload_wrong_version_and_cross_case(tmp_path):
    from longitudinal_impute.data import load_csv
    from longitudinal_impute.main_model import (
        MainModel,
        RowBlindV1Model,
        initial_arrays,
        initial_from_arrays,
        row_blind_initial_arrays,
        row_blind_initial_from_arrays,
    )
    from test_run import COVID_SCHEMA, FIXTURES, write

    schema = write(tmp_path, 'schema.toml', COVID_SCHEMA)
    data = load_csv(FIXTURES / 'covid_small.csv', schema)
    hidden = np.zeros_like(data.counts, dtype=bool)
    hidden[0, 2] = True

    main_m = MainModel(metadata=False, train_mask_rate=0.1, seed=0)
    rb_m = RowBlindV1Model(metadata=False, seed=0)

    q_payload = initial_arrays(main_m.prepare(data, hidden))
    rb_payload = row_blind_initial_arrays(rb_m.prepare(data, hidden))

    # 1) RowBlind v1 explicitly rejects Q-based payload from MainModel
    with pytest.raises(BaselineInputError, match='Q-based payload rejected'):
        row_blind_initial_from_arrays(data, hidden, q_payload, rb_m)

    # 2) MainModel explicitly rejects RowBlind v1 payload
    with pytest.raises(BaselineInputError, match='missing or unexpected arrays'):
        initial_from_arrays(data, hidden, rb_payload, main_m)

    # 3) Round-trip succeeds on exact same case
    loaded = row_blind_initial_from_arrays(data, hidden, rb_payload, rb_m)
    assert loaded.cache.case_key == str(rb_payload['case_key'].item())

    # 4) Rejects incompatible payload_version
    bad_ver = dict(rb_payload)
    bad_ver['payload_version'] = np.array('row_blind_v0_legacy')
    with pytest.raises(BaselineInputError, match='payload_version'):
        row_blind_initial_from_arrays(data, hidden, bad_ver, rb_m)

    # 5) Rejects cross-case (e.g., native payload applied to masked hidden or vice versa)
    native_payload = row_blind_initial_arrays(rb_m.prepare(data, np.zeros_like(hidden)))
    with pytest.raises(BaselineInputError, match='masks|case_key'):
        row_blind_initial_from_arrays(data, hidden, native_payload, rb_m)

    # 6) Rejects tampered ratios even when case_key matches
    tampered = dict(rb_payload)
    bad_ratios = rb_payload['ratios'].copy()
    first_pos = tuple(np.argwhere(rb_payload['support'])[0])
    bad_ratios[first_pos] += 1.0
    tampered['ratios'] = bad_ratios
    with pytest.raises(BaselineInputError, match='disagree with full CLR'):
        row_blind_initial_from_arrays(data, hidden, tampered, rb_m)


def test_p4_metadata_enabled_end_to_end_and_cli_failure_isolation(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    import json
    from longitudinal_impute import main_model
    from longitudinal_impute.data import check_completed, load_csv
    from longitudinal_impute.main_model import RowBlindV1Model
    from test_run import COVID_SCHEMA, FIXTURES, call

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # 1) Metadata enabled (location disabled by default) end-to-end fit + row-t invariance
        (tmp_path / 'data.csv').write_text(
            'id,time,total,a,b,c\n'
            'z,1,100,20,30,10\n'
            'z,2,100,0,25,15\n'
            'z,3,100,15,,25\n'
            'a,1,100,10,20,30\n'
            'a,2,100,,20,30\n'
            'b,1,100,12,18,20\n',
            encoding='utf-8',
        )
        (tmp_path / 'meta.csv').write_text(
            'continent,location,median_age,classification,group\n'
            'X,z,40,HIGH-INCOME,Full democracy\n'
            'Y,a,20,LOW-INCOME,Hybrid regime\n'
            'X,b,30,HIGH-INCOME,Flawed democracy\n',
            encoding='utf-8',
        )
        (tmp_path / 'schema.toml').write_text(
            '[dataset]\nentity="id"\ntime="time"\ntotal="total"\ntargets=["a","b","c"]\nmetadata_path="meta.csv"\n',
            encoding='utf-8',
        )
        data = load_csv(tmp_path / 'data.csv', tmp_path / 'schema.toml')
        mdl = RowBlindV1Model(channels=8, heads=2, max_epochs=2, batch_size=2, seed=5, metadata=True)
        out = mdl.impute(data)
        check_completed(data, out, np.zeros_like(data.counts, dtype=bool))
        assert set(mdl.network_.metadata_embeddings) == {'continent', 'classification', 'group'}
        assert 'location' not in mdl.network_.metadata_embeddings
        assert mdl.info_['trained'] is True

        # 2) Failed v1 run in CLI produces status=failed, no completed CSV, no accuracy; tsagris still succeeds
        monkeypatch.setattr(
            main_model, 'fit_row_blind_v1',
            lambda *a, **k: (_ for _ in ()).throw(NumericalError('controlled v1 numerical failure')),
        )
        fail_dir = tmp_path / 'fail_case'
        fail_dir.mkdir()
        code, run_out = call(
            fail_dir,
            FIXTURES / 'covid_small.csv',
            COVID_SCHEMA,
            '[tsagris]\n' + RB_V1_CFG,
            '--mask', 'random_cell', '--mask-rate', '.1', '--seeds', '7',
        )
        assert code == 1
        detail = json.loads((run_out / 'summary.json').read_text(encoding='utf-8'))
        assert detail['native']['row_blind_v1']['status'] == 'failed'
        assert detail['masked']['7']['models']['row_blind_v1']['status'] == 'failed'
        assert 'errors' not in detail['masked']['7']['models']['row_blind_v1']
        assert not (run_out / 'row_blind_v1_completed.csv').exists()
        assert detail['native']['tsagris']['status'] == 'ok'
        assert detail['masked']['7']['models']['tsagris']['status'] == 'ok'
        assert not detail['paired']['aggregate']
    finally:
        torch.set_num_threads(old_threads)


def test_p4_code_hashes_covers_v1_modules_and_refine_rejects_code_change(tmp_path):
    import hashlib
    import json
    from longitudinal_impute import run
    from test_run import COVID_SCHEMA, FIXTURES, write

    hashes = run.code_hashes()
    assert {'data.py', 'main_model.py', 'network.py', 'baselines/tsagris.py'} <= set(hashes)

    schema = write(tmp_path, 'schema.toml', COVID_SCHEMA)
    models = write(tmp_path, 'models.toml', RB_V1_CFG)
    init_dir, refine_dir = tmp_path / 'init', tmp_path / 'refine'
    assert run.main([
        '--data', str(FIXTURES / 'covid_small.csv'),
        '--schema', str(schema),
        '--models', str(models),
        '--stage', 'init', '--pass', 'native', '--output', str(init_dir),
    ]) == 0
    cfg_path = init_dir / 'config.json'
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    cfg['code_sha256']['network.py'] = '0' * 64
    cfg_path.write_text(json.dumps(cfg), encoding='utf-8')
    manifest_path = init_dir / 'artifacts.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['files']['config.json'] = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='code changed'):
        run.main(['--stage', 'refine', '--from-run', str(init_dir), '--output', str(refine_dir)])
    assert not refine_dir.exists()


# ---------------------------------------------------------------------------
# Phase 5: v1.1 opt-in stabilization options (supervise_complete_other,
# cosine lr_schedule, weight_decay, grad_clip, eval_every)
# ---------------------------------------------------------------------------


def test_p5_v1_1_supervise_complete_other_h_isolation_and_config_version():
    torch = pytest.importorskip('torch')
    from longitudinal_impute.data import check_completed
    from longitudinal_impute.main_model import (
        ROW_BLIND_V1_1_CONFIG_VERSION,
        ROW_BLIND_V1_CONFIG_VERSION,
        RowBlindV1Model,
        _visible_complete_other,
    )

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        data = make_v1_data()
        hidden = np.zeros_like(data.counts, dtype=bool)
        hidden[0, 2] = True  # row 0 was complete, now has a hidden cell -> must be excluded

        base = RowBlindV1Model(channels=8, heads=2, max_epochs=2, batch_size=2, seed=2, metadata=False)
        rb_view = base.prepare(data, hidden)
        comp_mask, other_vals = _visible_complete_other(rb_view)
        # Rows 0 (hidden), 2 (native NaN), 4 (native NaN) are incomplete; rows 1, 3, 5 are complete
        expected_complete = np.array([False, True, False, True, False, True])
        np.testing.assert_array_equal(comp_mask, expected_complete)
        np.testing.assert_allclose(other_vals[expected_complete], [0.60, 0.90, 0.50], atol=1e-12)

        # Default v1 preserves v1 config_version and complete_other_labels=0
        base.impute(data, hidden)
        assert base.info_['config_version'] == ROW_BLIND_V1_CONFIG_VERSION
        assert base.info_['complete_other_labels'] == 0
        assert base.info_['supervise_complete_other'] is False

        # v1.1 stabilized model: H perturbation must produce bit-identical counts & weights
        kw = dict(
            channels=8, heads=2, max_epochs=4, batch_size=2, seed=2, metadata=False,
            obs_tol=0.0, missing_tol=0.0,
            supervise_complete_other=True, lr_schedule='cosine',
            weight_decay=1e-4, grad_clip=1.0, eval_every=2,
        )
        m1 = RowBlindV1Model(**kw)
        out1 = m1.impute(data, hidden)
        check_completed(data, out1, hidden)
        w1 = [p.detach().clone() for p in m1.network_.parameters()]
        assert m1.info_['config_version'] == ROW_BLIND_V1_1_CONFIG_VERSION
        assert m1.info_['complete_other_labels'] == 3
        assert m1.info_['supervise_complete_other'] is True
        assert m1.info_['lr_schedule'] == 'cosine'
        assert m1.info_['weight_decay'] == pytest.approx(1e-4)
        assert m1.info_['grad_clip'] == pytest.approx(1.0)
        assert m1.info_['eval_every'] == 2
        assert m1.info_['final_lr'] == pytest.approx(m1.learning_rate * 0.01, rel=1e-6)

        changed = replace(data, counts=data.counts.copy(), rows=[dict(r) for r in data.rows])
        changed.counts[0, 2] = 45.0
        changed.rows[0]['c'] = '45.0'
        m2 = RowBlindV1Model(**kw)
        out2 = m2.impute(changed, hidden)
        np.testing.assert_array_equal(out1, out2)
        for a, b in zip(w1, m2.network_.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    finally:
        torch.set_num_threads(old_threads)


def test_p5_v1_1_eval_every_parity_validation_and_cli_replay(tmp_path):
    torch = pytest.importorskip('torch')
    import json
    from longitudinal_impute import run
    from longitudinal_impute.main_model import ROW_BLIND_V1_1_CONFIG_VERSION, RowBlindV1Model
    from test_run import COVID_SCHEMA, FIXTURES, write

    # Validation guards on new knobs
    with pytest.raises(BaselineInputError, match='supervise_complete_other'):
        RowBlindV1Model(supervise_complete_other=1)
    with pytest.raises(BaselineInputError, match='lr_schedule'):
        RowBlindV1Model(lr_schedule='linear')
    with pytest.raises(BaselineInputError, match='weight_decay'):
        RowBlindV1Model(weight_decay=-1e-4)
    with pytest.raises(BaselineInputError, match='grad_clip'):
        RowBlindV1Model(grad_clip=0.0)
    with pytest.raises(BaselineInputError, match='eval_every'):
        RowBlindV1Model(eval_every=0)

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # eval_every=3 vs eval_every=1 must give bit-identical counts and weights when obs_tol=0
        data = make_v1_data()
        common = dict(
            channels=8, heads=2, max_epochs=4, batch_size=2, seed=4, metadata=False,
            obs_tol=0.0, missing_tol=0.0,
            supervise_complete_other=True, lr_schedule='cosine', weight_decay=1e-4, grad_clip=1.0,
        )
        m_e1 = RowBlindV1Model(**common, eval_every=1)
        m_e3 = RowBlindV1Model(**common, eval_every=3)
        out_e1 = m_e1.impute(data)
        out_e3 = m_e3.impute(data)
        np.testing.assert_array_equal(out_e1, out_e3)
        for a, b in zip(m_e1.network_.parameters(), m_e3.network_.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert m_e1.info_['full_evaluations'] == 5  # initial + epochs 1, 2, 3, 4
        assert m_e3.info_['full_evaluations'] == 3  # initial + epoch 3 + final epoch 4
        assert m_e1.info_['steps'] == m_e3.info_['steps']
        assert m_e1.info_['e_obs'] == m_e3.info_['e_obs']

        # CLI run + replay (--stage evaluate) with v1.1 TOML options
        schema = write(tmp_path, 'schema.toml', COVID_SCHEMA)
        models = write(
            tmp_path, 'models.toml',
            '[v1_1]\n'
            'model="row_blind_v1"\n'
            'metadata=false\n'
            'channels=8\n'
            'heads=2\n'
            'max_epochs=4\n'
            'batch_size=2\n'
            'obs_tol=0.0\n'
            'missing_tol=0.0\n'
            'supervise_complete_other=true\n'
            'lr_schedule="cosine"\n'
            'weight_decay=1e-4\n'
            'grad_clip=1.0\n'
            'eval_every=2\n'
            'seed=0\n',
        )
        full_dir, eval_dir = tmp_path / 'full', tmp_path / 'eval'
        assert run.main([
            '--data', str(FIXTURES / 'covid_small.csv'),
            '--schema', str(schema),
            '--models', str(models),
            '--mask', 'random_cell', '--mask-rate', '.1', '--seeds', '7',
            '--output', str(full_dir),
        ]) == 0
        summary = json.loads((full_dir / 'summary.json').read_text(encoding='utf-8'))
        info = summary['masked']['7']['models']['v1_1']['info']
        assert info['config_version'] == ROW_BLIND_V1_1_CONFIG_VERSION
        assert info['supervise_complete_other'] is True
        assert info['lr_schedule'] == 'cosine'
        assert info['eval_every'] == 2
        assert info['full_evaluations'] == 3  # initial + ep2 + ep4

        assert run.main(['--stage', 'evaluate', '--from-run', str(full_dir), '--output', str(eval_dir)]) == 0
        replayed = json.loads((eval_dir / 'summary.json').read_text(encoding='utf-8'))
        assert replayed['rows'] == summary['rows']
    finally:
        torch.set_num_threads(old_threads)




