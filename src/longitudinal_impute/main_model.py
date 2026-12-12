"""Direct-composition main model, with explicit preparation and bounded refinement.

An InitialView owns only visible raw data and its temporary completion. Hidden
truth never survives in its numeric counts or CSV target fields. Torch imports
stay inside the neural path; configuration and complete-input fast paths use NumPy.
"""
from dataclasses import dataclass, replace
from datetime import date
import hashlib
import math
from time import perf_counter

import numpy as np

from .baselines.tsagris import TsagrisKNN
from .data import Dataset, model_input, restore_counts, check_completed, make_mask
from .errors import BaselineError, BaselineInputError, InsufficientDataError, NumericalError

ROW_BLIND_V1_METHOD = 'row_blind_attention_v1'
ROW_BLIND_V1_CONFIG_VERSION = 'row_blind_v1_single_run_capped_v1'
ROW_BLIND_V1_1_CONFIG_VERSION = 'row_blind_v1_1_stabilized_v1'
ROW_BLIND_V1_LIFECYCLE = 'single_run_capped'
ROW_BLIND_V1_CACHE_VERSION = 'row_blind_ratio_cache_v1'
ROW_BLIND_V1_CLR_FORMULA = 'clr_full_d_plus_other_zero_replace_delta_float64_v1'
ROW_BLIND_V1_HISTORY_COLUMNS = (
    'eval_index', 'epoch', 'partial_epoch', 'steps', 'loss',
    'e_obs', 'delta_missing', 'obs_ok', 'missing_ok', 'converged',
    'confirmation_only', 'seconds',
)


@dataclass
class InitialView:
    data: Dataset                  # visible raw counts; unknowns remain NaN
    counts: np.ndarray             # temporary completion, N x D
    observed_mask: np.ndarray      # N x (D+Other), before completion
    delta: float                   # visible min-positive / 2, frozen for this view


def _time_values(data):
    """Numeric visits or ISO calendar dates, with a shared origin across entities."""
    n = len(data.counts)
    if not n or data.times is None or len(data.times) != n or len(data.entities) != n:
        raise BaselineInputError('main time: one time and entity per nonempty row is required')
    try:
        times = np.array([float(t) for t in data.times])
    except (TypeError, ValueError):
        try:
            times = np.array([date.fromisoformat(t).toordinal() for t in data.times], dtype=float)
        except (TypeError, ValueError):
            raise BaselineInputError('main time: use numeric visits or ISO dates consistently') from None
    if not np.isfinite(times).all():
        raise BaselineInputError('main time: values must be finite')
    keys = set()
    for i, (entity, t) in enumerate(zip(data.entities, times)):
        if not entity or (entity, t) in keys:
            raise BaselineInputError('main time: empty entity or duplicate parsed time',
                                     context={'row': i, 'entity': entity})
        keys.add((entity, t))
    times -= times.min()
    if not np.isfinite(times).all():
        raise NumericalError('main time: relative times overflowed')
    return times


def pack_sequences(data, values):
    """Return (packed, times, valid_steps, row_indices); -1 marks padding.

    All entities are packed here; a later training loop may slice this first
    axis into minibatches. No data is resampled or interpolated.
    """
    times = _time_values(data)
    values = np.asarray(values)
    if values.ndim < 1 or values.shape[0] != len(times):
        raise BaselineInputError('pack: expected one value row per dataset row')
    entities = np.asarray(data.entities)
    groups = []
    for entity in sorted(set(data.entities)):
        rows = np.flatnonzero(entities == entity)
        groups.append(rows[np.argsort(times[rows], kind='stable')])
    shape = (len(groups), max(map(len, groups)))
    packed = np.zeros((*shape, *values.shape[1:]), dtype=values.dtype)
    packed_times = np.zeros(shape)
    row_indices = np.full(shape, -1, dtype=int)
    for b, rows in enumerate(groups):
        packed[b, :len(rows)] = values[rows]
        packed_times[b, :len(rows)] = times[rows]
        row_indices[b, :len(rows)] = rows
    return packed, packed_times, row_indices >= 0, row_indices


def unpack_sequences(packed, row_indices):
    """Restore exact CSV row order, ignoring padding; reject broken mappings."""
    packed, row_indices = np.asarray(packed), np.asarray(row_indices)
    if (row_indices.ndim != 2 or packed.ndim < 2 or packed.shape[:2] != row_indices.shape
            or not np.issubdtype(row_indices.dtype, np.integer) or (row_indices < -1).any()):
        raise BaselineInputError('unpack: invalid row mapping or shape')
    valid = row_indices >= 0
    rows = row_indices[valid]
    if not len(rows) or not np.array_equal(np.sort(rows), np.arange(len(rows))):
        raise BaselineInputError('unpack: row mapping must cover each CSV row exactly once')
    values = np.empty((len(rows), *packed.shape[2:]), dtype=packed.dtype)
    values[rows] = packed[valid]
    return values


def initialize(data, hidden=None, *, init_k=3):
    """Initialize one isolated visible view with the existing Tsagris/R2 route."""
    _time_values(data)
    if hidden is None:
        hidden = np.zeros(data.counts.shape, dtype=bool)
    # Reuse mask validation and visible-only Other derivation before any fit.
    values = model_input(data, hidden)
    observed = np.isfinite(values)
    positives = values[observed & (values > 0)]
    if not len(positives):
        raise InsufficientDataError('initialize: no visible positive proportion for CLR')
    delta = float(positives.min() / 2)
    if delta <= 0:
        raise NumericalError('initialize: CLR delta is not representable')
    visible = _visible_data(data, observed)
    raw = visible.counts
    model = TsagrisKNN(k=init_k)
    proposals = model.fit(values).predict(values)
    nothing = np.zeros(raw.shape, dtype=bool)
    completed = restore_counts(visible, proposals * visible.totals[:, None], nothing)
    check_completed(visible, completed, nothing)
    return InitialView(visible, completed, observed, delta)


def _visible_data(data, observed):
    """Scrub numeric and CSV target truth; shared by initializer and saved-state loader."""
    raw = np.where(observed[:, :-1], data.counts, np.nan)
    rows = [dict(row) for row in data.rows]
    for i, row in enumerate(rows):
        for j, target in enumerate(data.targets):
            if not observed[i, j]:
                row[target] = ''
    return replace(data, counts=raw, totals=data.totals.copy(), rows=rows,
                   fields=list(data.fields), lines=list(data.lines))


def prepare_views(data, hidden=None, *, train_mask=None, mask_rate=.1, seed=0, init_k=3):
    """Return inference view, training view, Q and proportion labels (NaN outside Q).

    Q is removed before the training initializer. Only labels, never features,
    carry its values. Evaluation truth is absent from both views.
    """
    inference = initialize(data, hidden, init_k=init_k)
    if train_mask is None:
        train_mask, _ = make_mask(inference.data, 'random_cell', mask_rate, seed)
    train_mask = np.asarray(train_mask)
    if (train_mask.shape != data.counts.shape or train_mask.dtype != bool
            or (train_mask & ~np.isfinite(inference.data.counts)).any()):
        raise BaselineInputError('train mask must be a boolean subset of visible targets')
    train_mask = train_mask.copy()
    labels = np.full(data.counts.shape, np.nan)
    labels[train_mask] = (inference.data.counts / inference.data.totals[:, None])[train_mask]
    training = initialize(inference.data, train_mask, init_k=init_k)
    return inference, training, train_mask, labels


def clr_features(view, counts=None):
    """CLR on a disposable feature copy; raw observed zeros remain untouched."""
    counts = view.counts if counts is None else np.asarray(counts)
    check_completed(view.data, counts, np.zeros(view.data.counts.shape, dtype=bool))
    other = view.data.totals - counts.sum(axis=1)
    # Validator already bounded negative roundoff by the shared budget tolerance.
    parts = np.column_stack((counts, np.maximum(other, 0.))) / view.data.totals[:, None]
    if not np.isfinite(view.delta) or view.delta <= 0:
        raise NumericalError('CLR: delta must be finite and positive')
    parts[parts == 0] = view.delta
    logs = np.log(parts)
    z = logs - logs.mean(axis=1, keepdims=True)
    if not np.isfinite(z).all():
        raise NumericalError('CLR: non-finite features')
    return z


def allocate_residual(proposals, raw_counts, totals):
    """Differentiable R2 allocation; torch tensors, counts remain float64."""
    import torch
    if (raw_counts.ndim != 2 or not len(raw_counts) or raw_counts.shape[1] < 2
            or proposals.shape != (len(raw_counts), raw_counts.shape[1] + 1)
            or totals.shape != (len(raw_counts),)):
        raise BaselineInputError('allocation: expected N x D counts, N x (D+Other) proposals, N totals')
    if (not torch.isfinite(proposals).all() or (proposals < 0).any()
            or torch.isinf(raw_counts).any() or (raw_counts < 0).any()
            or not torch.isfinite(totals).all() or (totals <= 0).any()):
        raise BaselineInputError('allocation: nonnegative finite weights/counts and positive totals required')
    raw, totals = raw_counts.to(torch.float64), totals.to(torch.float64)
    weights = proposals.to(torch.float64)
    visible = torch.isfinite(raw)
    anchors = torch.where(visible, raw, 0.)
    residual = totals - anchors.sum(dim=-1)
    if (residual < 0).any():
        raise BaselineInputError('allocation: visible counts exceed total')
    free = torch.cat((~visible, torch.ones_like(visible[:, :1])), dim=-1)
    weights = torch.where(free, weights, 0.)
    scale = weights.max(dim=-1, keepdim=True).values
    active = (~visible).any(dim=-1) & (residual > 0)
    if ((scale.squeeze(-1) == 0) & active).any():
        raise NumericalError('allocation: no proposed mass for missing targets and Other')
    scaled = weights / torch.where(scale > 0, scale, 1.)
    total_weight = scaled.sum(dim=-1, keepdim=True)
    allocation = scaled / torch.where(total_weight > 0, total_weight, 1.) * residual[:, None]
    return torch.where(visible, anchors, allocation[:, :-1])


def masked_composition_loss(proposals, raw_counts, totals, train_mask, labels):
    """Proportion MSE on Q only; labels outside Q are never read."""
    import torch
    if (train_mask.shape != raw_counts.shape or train_mask.dtype != torch.bool
            or labels.shape != raw_counts.shape or not train_mask.any()
            or (train_mask & torch.isfinite(raw_counts)).any()):
        raise BaselineInputError('loss: nonempty Q must be missing in the training input')
    truth = labels[train_mask]
    if not torch.isfinite(truth).all() or (truth < 0).any() or (truth > 1).any():
        raise BaselineInputError('loss: Q needs finite proportion labels in [0, 1]')
    counts = allocate_residual(proposals, raw_counts, totals)
    predicted = (counts / totals[:, None])[train_mask]
    return (predicted - truth).square().mean()


def train_one_round(network, view, train_mask, labels, *, epochs=10, batch_size=8, learning_rate=1e-3):
    """Fit on one fixed safe training view, without updating its imputed counts."""
    import torch
    for name, value in (('epochs', epochs), ('batch_size', batch_size)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise BaselineInputError(f'train: {name} must be a positive integer')
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise BaselineInputError('train: learning_rate must be finite and positive')
    train_mask, labels = np.asarray(train_mask), np.asarray(labels)
    if (train_mask.shape != view.data.counts.shape or train_mask.dtype != bool
            or labels.shape != train_mask.shape or not train_mask.any()
            or (train_mask & np.isfinite(view.data.counts)).any()):
        raise BaselineInputError('train: nonempty Q must be missing in the training view')
    truth = labels[train_mask]
    if not np.isfinite(truth).all() or (truth < 0).any() or (truth > 1).any():
        raise BaselineInputError('train: Q needs finite proportion labels in [0, 1]')
    tensors, indices = _network_inputs(network, view)
    features, observed, times, valid = tensors
    metadata = _metadata_inputs(network, view.data)
    device = features.device
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    network.train()
    steps, mean_loss = 0, None
    for _ in range(epochs):
        loss_sum = 0.
        for start in range(0, len(indices), batch_size):
            end = start + batch_size
            rows = indices[start:end][indices[start:end] >= 0]
            q = train_mask[rows]
            if not q.any():
                continue  # No labels in these entities, not a successful training step.
            optimizer.zero_grad(set_to_none=True)
            args = (features[start:end], observed[start:end], times[start:end], valid[start:end])
            proposals = network(*args) if metadata is None else network(
                *args, {key: value[start:end] for key, value in metadata.items()})
            proposals = proposals[valid[start:end]]
            loss = masked_composition_loss(
                proposals, torch.as_tensor(view.data.counts[rows], dtype=torch.float64, device=device),
                torch.as_tensor(view.data.totals[rows], dtype=torch.float64, device=device),
                torch.as_tensor(q, device=device),
                torch.as_tensor(labels[rows], dtype=torch.float64, device=device))
            if not torch.isfinite(loss):
                raise NumericalError('train: non-finite loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in network.parameters()):
                raise NumericalError('train: non-finite gradient')
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in network.parameters()):
                raise NumericalError('train: non-finite weights after optimizer step')
            loss_sum += float(loss.detach()) * int(q.sum())
            steps += 1
        mean_loss = loss_sum / int(train_mask.sum())
    return {'loss': mean_loss, 'epochs': epochs, 'steps': steps, 'train_cells': int(train_mask.sum())}


def predict_counts(network, view, *, batch_size=8):
    """Network proposals → authoritative NumPy restoration → checked raw counts."""
    import torch
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise BaselineInputError('predict: batch_size must be a positive integer')
    tensors, indices = _network_inputs(network, view)
    features, observed, times, valid = tensors
    metadata = _metadata_inputs(network, view.data)
    packed = np.zeros(features.shape, dtype=np.float64)
    network.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            end = start + batch_size
            args = (features[start:end], observed[start:end], times[start:end], valid[start:end])
            p = network(*args) if metadata is None else network(
                *args, {key: value[start:end] for key, value in metadata.items()})
            packed[start:end] = p.cpu().numpy()
    proposals = unpack_sequences(packed, indices)
    nothing = np.zeros(view.data.counts.shape, dtype=bool)
    counts = restore_counts(view.data, proposals * view.data.totals[:, None], nothing)
    check_completed(view.data, counts, nothing)
    return counts


def _metadata_inputs(network, data):
    """Use the current view and precisely pack_sequences' sorted entity axis."""
    import torch
    spec = getattr(network, 'metadata_spec', None)
    if spec is None:
        return None
    if data.metadata is None:
        raise BaselineInputError('metadata: static entity records required')
    parameter = next(network.parameters())
    try:
        records = [data.metadata[entity] for entity in sorted(set(data.entities))]
        tensors = {field: torch.tensor([vocab[row[field]] for row in records],
                                      dtype=torch.long, device=parameter.device)
                   for field, vocab in spec['vocabularies'].items()}
        ages = np.array([row['median_age'] for row in records], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise BaselineInputError(f'metadata: missing entity or unknown label: {exc}') from exc
    if not np.isfinite(ages).all():
        raise BaselineInputError('metadata: finite age required')
    tensors['median_age'] = torch.as_tensor(
        ((ages - spec['age_mean']) / spec['age_sd'])[:, None],
        dtype=parameter.dtype, device=parameter.device)
    return tensors


def _network_inputs(network, view):
    """Pack the same row map for features and masks; never pass labels to forward."""
    import torch
    features, times, valid, indices = pack_sequences(view.data, clr_features(view))
    observed = pack_sequences(view.data, view.observed_mask)[0]
    parameter = next(network.parameters())
    tensors = (torch.as_tensor(features, dtype=parameter.dtype, device=parameter.device),
               torch.as_tensor(observed, device=parameter.device),
               torch.as_tensor(times, dtype=parameter.dtype, device=parameter.device),
               torch.as_tensor(valid, device=parameter.device))
    return tensors, indices


def refine(network, inference, training, train_mask, labels, *, outer_iters=5, tol=1e-4,
           epochs_per_iter=10, batch_size=8, learning_rate=1e-3):
    """Bounded warm-start refinement; train and inference views stay separate."""
    if not isinstance(outer_iters, int) or isinstance(outer_iters, bool) or outer_iters < 1:
        raise BaselineInputError('refine: outer_iters must be a positive integer')
    if not np.isfinite(tol) or tol < 0:
        raise BaselineInputError('refine: tol must be finite and nonnegative')
    missing = ~inference.observed_mask[:, :-1]
    history, converged = [], False
    if not missing.any():
        return inference.counts.copy(), {'iterations': 0, 'converged': None,
                                        'termination_reason': 'no_missing', 'history': history}
    for iteration in range(1, outer_iters + 1):
        start = perf_counter()
        before = inference.counts
        stage = 'train'
        try:
            fit = train_one_round(network, training, train_mask, labels, epochs=epochs_per_iter,
                                  batch_size=batch_size, learning_rate=learning_rate)
            stage = 'training_prediction'
            training.counts = predict_counts(network, training, batch_size=batch_size)
            check_completed(training.data, training.counts, np.zeros(training.counts.shape, bool))
            stage = 'inference_prediction'
            inference.counts = predict_counts(network, inference, batch_size=batch_size)
            check_completed(inference.data, inference.counts, np.zeros(inference.counts.shape, bool))
        except BaselineError as exc:
            raise exc.add_context(stage=stage, iteration=iteration)
        except (ValueError, RuntimeError) as exc:
            raise NumericalError(f'main {stage}: {exc}',
                                 context={'stage': stage, 'iteration': iteration}) from exc
        change = float((np.abs(inference.counts - before) / inference.data.totals[:, None])[missing].max())
        converged = change <= tol
        history.append({'iteration': iteration, 'loss': fit['loss'],
                        'max_change_proportion': change, 'converged': converged,
                        'seconds': perf_counter() - start})
        print(f'[main] iteration={iteration} loss={fit["loss"]:.6g} '
              f'max_change_proportion={change:.6g} converged={converged} '
              f'seconds={history[-1]["seconds"]:.3g}')
        if converged:
            break
    return inference.counts.copy(), {'iterations': len(history), 'converged': converged,
                                     'termination_reason': 'tolerance' if converged else 'max_iter',
                                     'history': history}


class MainModel:
    """Small counts-facing orchestrator; configuration must not import torch."""
    def __init__(self, *, init_k=3, channels=32, heads=4, outer_iters=5, epochs_per_iter=10,
                 batch_size=8, learning_rate=1e-3, tol=1e-4, train_mask_rate=.1, seed=0, device='cpu',
                 metadata=True, metadata_location=False):
        integers = {'init_k': init_k, 'channels': channels, 'heads': heads,
                    'outer_iters': outer_iters, 'epochs_per_iter': epochs_per_iter, 'batch_size': batch_size}
        for name, value in integers.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise BaselineInputError(f'main: {name} must be a positive integer')
        if channels < 2 or channels % 2 or channels % heads:
            raise BaselineInputError('main: channels must be even and divisible by heads')
        for name, value in (('learning_rate', learning_rate), ('tol', tol), ('train_mask_rate', train_mask_rate)):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value):
                raise BaselineInputError(f'main: {name} must be a finite number')
        if learning_rate <= 0 or tol < 0 or not 0 <= train_mask_rate < 1:
            raise BaselineInputError('main: learning_rate > 0, tol >= 0, train_mask_rate in [0, 1) required')
        if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**63:
            raise BaselineInputError('main: seed must be an integer in [0, 2**63)')
        if device != 'cpu':
            raise BaselineInputError('main: this version supports device="cpu" only')
        self.init_k, self.channels, self.heads = init_k, channels, heads
        self.outer_iters, self.epochs_per_iter, self.batch_size = outer_iters, epochs_per_iter, batch_size
        self.learning_rate, self.tol, self.train_mask_rate = learning_rate, tol, train_mask_rate
        self.seed, self.device = seed, device
        if not isinstance(metadata, bool) or not isinstance(metadata_location, bool):
            raise BaselineInputError('metadata flags must be boolean')
        self.metadata, self.metadata_location = metadata, metadata_location
        self.network_, self.info_ = None, {}

    def _fit_metadata(self, data):
        if not self.metadata:
            return None
        if data.metadata is None:
            raise BaselineInputError('metadata: static entity records required')
        fields = ['continent', 'classification', 'group']
        if self.metadata_location:
            fields.insert(1, 'location')
        try:
            records = [data.metadata[entity] for entity in sorted(set(data.entities))]
            vocabularies = {field: {label: i for i, label in enumerate(sorted({row[field] for row in records}))}
                            for field in fields}
            ages = np.array([row['median_age'] for row in records], dtype=float)
        except (KeyError, TypeError, ValueError) as exc:
            raise BaselineInputError(f'metadata: invalid entity records: {exc}') from exc
        mean, sd = float(ages.mean()), float(ages.std())
        if not np.isfinite(ages).all() or not np.isfinite(mean) or not np.isfinite(sd) or sd <= 0:
            raise BaselineInputError('metadata: finite ages and positive sd required')
        return {'vocabularies': vocabularies, 'age_mean': mean, 'age_sd': sd}

    def prepare(self, data, hidden=None):
        """Torch-free stage boundary, also used by the full path."""
        _time_values(data)
        if hidden is None:
            hidden = np.zeros(data.counts.shape, bool)
        values = model_input(data, hidden)
        if np.isfinite(values[:, :-1]).all():
            return None
        initial = prepare_views(data, hidden, seed=self.seed, mask_rate=self.train_mask_rate, init_k=self.init_k)
        if not initial[2].any():
            raise InsufficientDataError('main: nonempty training Q required; no mask redraw or fallback')
        return initial

    def impute(self, data, hidden=None, *, initial=None):
        # Reset on EVERY call, including a failed refit: never expose stale weights/results.
        self.network_ = None
        self.info_ = {'method': 'iterative_direct_composition', 'budget_policy': 'R2',
                      'seed': self.seed, 'device': self.device, 'trained': False,
                      'iterations': 0, 'converged': None, 'history': []}
        stage = 'input'
        try:
            _time_values(data)
            metadata_spec = self._fit_metadata(data)
            if metadata_spec is not None:
                self.info_['metadata'] = metadata_spec
            if hidden is None:
                hidden = np.zeros(data.counts.shape, bool)
            values = model_input(data, hidden)  # validates H without exposing its truth
            if np.isfinite(values[:, :-1]).all():
                completed = data.counts.copy()
                check_completed(data, completed, hidden)
                self.info_['termination_reason'] = 'no_missing'
                return completed
            stage = 'initialize'
            inference, training, q, labels = self.prepare(data, hidden) if initial is None else initial
            if not q.any():
                raise InsufficientDataError('main: nonempty training Q required; no mask redraw or fallback')
            stage = 'torch_setup'
            try:
                import torch
                from .network import CompositionNet
            except (ImportError, OSError) as exc:
                raise BaselineInputError('main requires extra main: uv sync --frozen --extra main --extra test; '
                                         f'original import error: {exc}') from exc
            # Isolate construction RNG; training has no dropout or random batch shuffle.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.seed)
                args = (len(data.targets) + 1, self.channels, self.heads)
                network = (CompositionNet(*args) if metadata_spec is None else
                           CompositionNet(*args, metadata_spec=metadata_spec))
            stage = 'refine'
            completed, result = refine(network, inference, training, q, labels,
                                       outer_iters=self.outer_iters, tol=self.tol,
                                       epochs_per_iter=self.epochs_per_iter, batch_size=self.batch_size,
                                       learning_rate=self.learning_rate)
            check_completed(data, completed, hidden)
            self.network_ = network
            self.info_.update(result, trained=True, train_cells=int(q.sum()),
                              delta_inference=inference.delta, delta_training=training.delta)
            return completed
        except BaselineError as exc:
            self.info_.update(termination_reason='failed', error=str(exc))
            raise exc.add_context(stage=exc.context.get('stage', stage))
        except (ValueError, RuntimeError) as exc:
            self.info_.update(termination_reason='failed', error=str(exc))
            raise NumericalError(f'main {stage}: {exc}', context={'stage': stage}) from exc


def initial_arrays(initial):
    """Numeric-only NPZ payload; no dataset object, CSV truth, torch or pickle."""
    if initial is None:
        return {'no_missing': np.array(True)}
    inference, training, q, labels = initial
    return {'no_missing': np.array(False), 'inference': inference.counts, 'training': training.counts,
            'q': q, 'labels': labels, 'delta_inference': np.array(inference.delta),
            'delta_training': np.array(training.delta)}


def initial_from_arrays(data, hidden, arrays, model):
    """Validate saved state against allowed raw input, without fitting an initializer."""
    _time_values(data)
    values = model_input(data, hidden)
    no_missing = np.isfinite(values[:, :-1]).all()
    flag = arrays.get('no_missing')
    if flag is None or flag.shape != () or flag.dtype != bool or bool(flag) != no_missing:
        raise BaselineInputError('initial artifact: invalid no_missing flag')
    if no_missing:
        if set(arrays) != {'no_missing'}:
            raise BaselineInputError('initial artifact: unexpected no_missing payload')
        return None
    expected_keys = {'no_missing', 'inference', 'training', 'q', 'labels', 'delta_inference', 'delta_training'}
    if set(arrays) != expected_keys:
        raise BaselineInputError('initial artifact: missing or unexpected arrays')
    observed = np.isfinite(values)
    visible = _visible_data(data, observed)
    q = arrays['q']
    if q.shape != data.counts.shape or q.dtype != bool or not q.any() or (q & ~observed[:, :-1]).any():
        raise BaselineInputError('initial artifact: invalid Q mask')
    expected_q = make_mask(visible, 'random_cell', model.train_mask_rate, model.seed)[0]
    if not np.array_equal(q, expected_q):
        raise BaselineInputError('initial artifact: Q does not match the configured recipe')
    labels = np.full(data.counts.shape, np.nan)
    labels[q] = (visible.counts / visible.totals[:, None])[q]
    if not np.array_equal(labels, arrays['labels'], equal_nan=True):
        raise BaselineInputError('initial artifact: labels do not match visible Q')
    result = []
    for name, mask in (('inference', hidden), ('training', hidden | q)):
        parts = model_input(data, mask)
        positives = parts[np.isfinite(parts) & (parts > 0)]
        expected_delta = float(positives.min() / 2)
        delta = arrays[f'delta_{name}']
        if delta.shape != () or not np.isfinite(delta) or float(delta) != expected_delta:
            raise BaselineInputError('initial artifact: incompatible CLR delta')
        raw = _visible_data(data, np.isfinite(parts))
        counts = arrays[name]
        check_completed(raw, counts, np.zeros(data.counts.shape, bool))
        result.append(InitialView(raw, counts.copy(), np.isfinite(parts), expected_delta))
    return result[0], result[1], q.copy(), labels


# ---------------------------------------------------------------------------
# Row-blind attention v1 (single-run capped lifecycle, approved 2026-12-10)
# ---------------------------------------------------------------------------


@dataclass
class RatioContextCache:
    """Case-bound immutable float64 logratio cache for row-blind attention v1.

    Stores only completion-invariant pairwise CLR differences v[s, a] = Z[s, a] - Z[s, r(s)]
    for originally observed positive targets a in P on rows s with >= 2 entries in P,
    where r(s) is the lowest-index target in P. Never stores learned projections/embeddings.
    """
    ratios: np.ndarray            # N x D float64, read-only; 0.0 outside support
    support: np.ndarray           # N x D bool, read-only; True iff row has >=2 in P and (s,a) in P
    reference: np.ndarray         # N int64, read-only; lowest-index target in P, or -1
    row_has_context: np.ndarray   # N bool, read-only; True iff row has >=2 in P
    case_key: str                 # SHA-256 binding raw visible data, O, P, order, totals, delta, version
    version: str = ROW_BLIND_V1_CACHE_VERSION
    clr_formula: str = ROW_BLIND_V1_CLR_FORMULA
    delta: float = 0.0


@dataclass
class RowBlindView:
    """Single isolated visible view, frozen O/M/P/y, and immutable ratio cache for v1."""
    view: InitialView
    observed_targets: np.ndarray  # N x D bool (O), read-only
    missing_targets: np.ndarray   # N x D bool (M = ~O), read-only
    positive_support: np.ndarray  # N x D bool (P = O & (raw_count > 0)), read-only
    labels: np.ndarray            # N x D float64 (y = raw_count / total on O, NaN outside O), read-only
    cache: RatioContextCache
    timings: dict[str, float]


def _freeze_array(arr):
    out = np.array(arr, copy=True)
    out.setflags(write=False)
    return out


def _validate_positive_proportions(visible_counts, totals, positive_support):
    """Require finite, strictly positive float64 proportions for every P endpoint before init."""
    counts64 = np.asarray(visible_counts, dtype=np.float64)
    totals64 = np.asarray(totals, dtype=np.float64)
    if not np.isfinite(totals64).all() or (totals64 <= 0).any():
        raise NumericalError('row_blind_v1: totals must be finite and positive',
                             context={'reason': 'invalid_totals'})
    pos_rows, pos_cols = np.nonzero(positive_support)
    if not len(pos_rows):
        return
    with np.errstate(under='ignore', over='ignore', invalid='ignore'):
        props = counts64[pos_rows, pos_cols] / totals64[pos_rows]
    bad_nonfinite = np.flatnonzero(~np.isfinite(props))
    if len(bad_nonfinite):
        idx = int(bad_nonfinite[0])
        r, c = int(pos_rows[idx]), int(pos_cols[idx])
        raise NumericalError(f'row {r}, feature {c}: nonfinite positive observed proportion',
                             context={'row': r, 'feature': c, 'reason': 'nonfinite_positive_proportion'})
    bad_underflow = np.flatnonzero(props <= 0.0)
    if len(bad_underflow):
        idx = int(bad_underflow[0])
        r, c = int(pos_rows[idx]), int(pos_cols[idx])
        raise NumericalError(f'row {r}, feature {c}: positive_proportion_underflow',
                             context={'row': r, 'feature': c, 'reason': 'positive_proportion_underflow'})


def _ratio_cache_key(visible_data, observed_targets, positive_support, delta, *,
                     version=ROW_BLIND_V1_CACHE_VERSION, clr_formula=ROW_BLIND_V1_CLR_FORMULA):
    """Deterministic SHA-256 key binding cache to exact visible case, masks, order, totals, delta."""
    h = hashlib.sha256()
    for tag in (version, clr_formula):
        b = tag.encode('utf-8')
        h.update(len(b).to_bytes(8, 'little'))
        h.update(b)
    h.update(np.float64(delta).tobytes())
    for seq in (visible_data.targets, visible_data.entities, visible_data.times or ()):
        h.update(len(seq).to_bytes(8, 'little'))
        for item in seq:
            b = str(item).encode('utf-8')
            h.update(len(b).to_bytes(8, 'little'))
            h.update(b)
    totals64 = np.ascontiguousarray(visible_data.totals, dtype=np.float64)
    obs = np.ascontiguousarray(observed_targets, dtype=bool)
    pos = np.ascontiguousarray(positive_support, dtype=bool)
    raw_visible = np.ascontiguousarray(
        np.where(obs, np.asarray(visible_data.counts, dtype=np.float64) + 0.0, np.nan),
        dtype=np.float64,
    )
    for arr in (totals64, obs, pos, raw_visible):
        h.update(str(arr.shape).encode('ascii'))
        h.update(arr.tobytes())
    return h.hexdigest()


def compute_ratios_from_full_z(z_full, positive_support):
    """Compute float64 pairwise CLR differences v[s, a] = Z[s, a] - Z[s, r(s)] on P.

    Only rows with >= 2 entries in positive_support have valid numeric context.
    Reference r(s) is the lowest-index target in P. Other is excluded.
    """
    z = np.asarray(z_full)
    pos = np.asarray(positive_support)
    if z.dtype != np.float64:
        raise BaselineInputError('ratio cache: full CLR Z must remain float64 through pair subtraction')
    if z.ndim != 2 or pos.ndim != 2 or z.shape[0] != pos.shape[0] or z.shape[1] != pos.shape[1] + 1:
        raise BaselineInputError('ratio cache: expected N x (D+1) full Z and N x D positive support')
    if pos.dtype != bool:
        raise BaselineInputError('ratio cache: positive_support must be boolean')
    if not np.isfinite(z).all():
        raise NumericalError('ratio cache: full CLR Z must be finite')
    n, d = pos.shape
    ratios = np.zeros((n, d), dtype=np.float64)
    support = np.zeros((n, d), dtype=bool)
    reference = np.full(n, -1, dtype=np.int64)
    row_has_context = np.zeros(n, dtype=bool)
    for s in range(n):
        cols = np.flatnonzero(pos[s])
        if len(cols) >= 2:
            r = int(cols[0])
            row_has_context[s] = True
            reference[s] = r
            support[s, cols] = True
            diff = z[s, cols] - z[s, r]
            if not np.isfinite(diff).all():
                raise NumericalError(f'row {s}: non-finite CLR ratio difference',
                                     context={'row': s, 'reason': 'nonfinite_ratio'})
            ratios[s, cols] = diff
    return ratios, support, reference, row_has_context


def build_ratio_cache(view, observed_targets, positive_support, z_init=None):
    """Build an immutable case-bound RatioContextCache from float64 full CLR."""
    obs = np.asarray(observed_targets, dtype=bool)
    pos = np.asarray(positive_support, dtype=bool)
    if obs.shape != view.data.counts.shape or pos.shape != obs.shape:
        raise BaselineInputError('ratio cache: O and P shapes must match target counts')
    if (pos & ~obs).any():
        raise BaselineInputError('ratio cache: positive support P must be a subset of O')
    if z_init is None:
        z_init = clr_features(view, view.counts)
    ratios, support, reference, row_has_context = compute_ratios_from_full_z(z_init, pos)
    case_key = _ratio_cache_key(view.data, obs, pos, view.delta)
    return RatioContextCache(
        ratios=_freeze_array(ratios),
        support=_freeze_array(support),
        reference=_freeze_array(reference),
        row_has_context=_freeze_array(row_has_context),
        case_key=case_key,
        version=ROW_BLIND_V1_CACHE_VERSION,
        clr_formula=ROW_BLIND_V1_CLR_FORMULA,
        delta=float(view.delta),
    )


def validate_ratio_cache(view, cache, *, observed_targets=None, positive_support=None):
    """Verify cache matches the exact visible view, case_key, version, shapes, and support."""
    if not isinstance(cache, RatioContextCache):
        raise BaselineInputError('ratio cache: expected RatioContextCache instance')
    if cache.version != ROW_BLIND_V1_CACHE_VERSION or cache.clr_formula != ROW_BLIND_V1_CLR_FORMULA:
        raise BaselineInputError('ratio cache: incompatible cache version or CLR formula')
    obs = view.observed_mask[:, :-1] if observed_targets is None else np.asarray(observed_targets, dtype=bool)
    pos = (obs & (np.where(obs, view.data.counts, 0.0) > 0)
           if positive_support is None else np.asarray(positive_support, dtype=bool))
    n, d = view.data.counts.shape
    if (cache.ratios.shape != (n, d) or cache.ratios.dtype != np.float64
            or cache.support.shape != (n, d) or cache.support.dtype != bool
            or cache.reference.shape != (n,) or cache.reference.dtype != np.int64
            or cache.row_has_context.shape != (n,) or cache.row_has_context.dtype != bool):
        raise BaselineInputError('ratio cache: invalid array shapes or dtypes')
    if not np.isfinite(cache.delta) or float(cache.delta) != float(view.delta):
        raise BaselineInputError('ratio cache: incompatible CLR delta')
    expected_key = _ratio_cache_key(view.data, obs, pos, view.delta)
    if cache.case_key != expected_key:
        raise BaselineInputError('ratio cache: case_key mismatch (stale or cross-case cache rejected)')
    if (cache.support & ~pos).any():
        raise BaselineInputError('ratio cache: support contains non-positive or unobserved cells')
    expected_has = pos.sum(axis=1) >= 2
    if not np.array_equal(cache.row_has_context, expected_has):
        raise BaselineInputError('ratio cache: row_has_context disagrees with P')
    expected_support = pos & expected_has[:, None]
    if not np.array_equal(cache.support, expected_support):
        raise BaselineInputError('ratio cache: support disagrees with rows having >=2 positive endpoints')
    expected_ref = np.full(n, -1, dtype=np.int64)
    for s in np.flatnonzero(expected_has):
        expected_ref[s] = int(np.flatnonzero(pos[s])[0])
    if not np.array_equal(cache.reference, expected_ref):
        raise BaselineInputError('ratio cache: reference indices disagree with lowest-index P')
    if not np.isfinite(cache.ratios[cache.support]).all() or (cache.ratios[~cache.support] != 0.0).any():
        raise BaselineInputError('ratio cache: non-finite supported ratios or nonzero masked ratios')


def support_diagnostics(data, cache):
    """Compute support sparsity and null-only query statistics for row-blind attention v1."""
    n, d = cache.support.shape
    k = d + 1
    entities = np.asarray(data.entities)
    unique_entities = sorted(set(data.entities))
    visit_counts = [int((entities == e).sum()) for e in unique_entities]
    null_only_target = 0
    for e in unique_entities:
        rows = np.flatnonzero(entities == e)
        # For each target a, count how many visits s in this entity have valid support[s, a].
        col_counts = cache.support[rows].sum(axis=0)  # shape (D,)
        # Query (t, a) has an eligible s != t iff col_counts[a] - int(support[t, a]) > 0.
        other_counts = col_counts[None, :] - cache.support[rows].astype(np.int64)
        null_only_target += int((other_counts == 0).sum())
    # Other component always has no ratio source and uses null in temporal attention.
    null_only_all = null_only_target + n
    total_target = n * d
    total_all = n * k
    rows_ge2 = int(cache.row_has_context.sum())
    return {
        'total_rows': int(n),
        'rows_with_ge2_positives': rows_ge2,
        'frac_rows_with_ge2_positives': float(rows_ge2 / n) if n else 0.0,
        'total_target_queries': int(total_target),
        'null_only_target_queries': int(null_only_target),
        'frac_null_only_target_queries': float(null_only_target / total_target) if total_target else 0.0,
        'total_all_queries': int(total_all),
        'null_only_all_queries': int(null_only_all),
        'frac_null_only_all_queries': float(null_only_all / total_all) if total_all else 0.0,
        'entity_visit_counts': {
            'num_entities': len(unique_entities),
            'min': int(min(visit_counts)) if visit_counts else 0,
            'median': float(np.median(visit_counts)) if visit_counts else 0.0,
            'max': int(max(visit_counts)) if visit_counts else 0,
            'single_visit_entities': int(sum(1 for c in visit_counts if c == 1)),
        },
    }


def prepare_row_blind_view(data, hidden=None, *, init_k=3):
    """Scrub H, freeze O/M/P/y, validate numerical domain, initialize once, and build ratio cache.

    Returns None when M is empty (no missing targets). Torch-free.
    """
    _time_values(data)
    if hidden is None:
        hidden = np.zeros(data.counts.shape, dtype=bool)
    values = model_input(data, hidden)
    observed_all = np.isfinite(values)
    # Scrub evaluation H from both numeric counts and CSV target text BEFORE any preprocessing.
    visible = _visible_data(data, observed_all)
    obs = np.isfinite(visible.counts)
    miss = ~obs
    if not miss.any():
        return None
    if not obs.any():
        raise InsufficientDataError('row_blind_v1: insufficient_observed_labels',
                                    context={'reason': 'insufficient_observed_labels'})
    pos = obs & (visible.counts > 0)
    # Numerical domain check on all positive endpoints BEFORE initializer/CLR.
    _validate_positive_proportions(visible.counts, visible.totals, pos)
    labels = np.full(visible.counts.shape, np.nan, dtype=np.float64)
    with np.errstate(under='ignore', over='ignore', invalid='ignore'):
        obs_props = (np.asarray(visible.counts, dtype=np.float64) / np.asarray(visible.totals, dtype=np.float64)[:, None])[obs]
    if not np.isfinite(obs_props).all() or (obs_props < 0.0).any() or (obs_props > 1.0 + 1e-12).any():
        raise NumericalError('row_blind_v1: invalid observed proportion labels',
                             context={'reason': 'invalid_observed_labels'})
    labels[obs] = np.minimum(obs_props, 1.0)
    t_init = perf_counter()
    view = initialize(visible, init_k=init_k)
    init_seconds = perf_counter() - t_init
    t_cache = perf_counter()
    z_init = clr_features(view, view.counts)
    cache = build_ratio_cache(view, obs, pos, z_init=z_init)
    cache_seconds = perf_counter() - t_cache
    return RowBlindView(
        view=view,
        observed_targets=_freeze_array(obs),
        missing_targets=_freeze_array(miss),
        positive_support=_freeze_array(pos),
        labels=_freeze_array(labels),
        cache=cache,
        timings={'initialize_seconds': init_seconds, 'cache_seconds': cache_seconds},
    )


def _row_blind_network_inputs(network, rb_view, counts=None):
    """Build full-Z float64 tensor and packed immutable ratio_cache tensors for RowBlindCompositionNet.

    Keeps full Z and cached ratios in float64 (never casts Z to float32 before pair subtraction).
    Returns (tensors, ratio_cache_tensors, indices, full_z_seconds).
    """
    import torch
    validate_ratio_cache(
        rb_view.view,
        rb_view.cache,
        observed_targets=rb_view.observed_targets,
        positive_support=rb_view.positive_support,
    )
    t0 = perf_counter()
    z_full = clr_features(rb_view.view, rb_view.view.counts if counts is None else counts)
    packed_z, packed_times, valid, indices = pack_sequences(rb_view.view.data, z_full)
    packed_obs = pack_sequences(rb_view.view.data, rb_view.view.observed_mask)[0]
    packed_ratios = pack_sequences(rb_view.view.data, rb_view.cache.ratios)[0]
    packed_support = pack_sequences(rb_view.view.data, rb_view.cache.support)[0]
    packed_ref = pack_sequences(rb_view.view.data, rb_view.cache.reference)[0]
    packed_ref = np.where(valid, packed_ref, -1)
    parameter = next(network.parameters())
    device = parameter.device
    tensors = (
        torch.as_tensor(packed_z, dtype=torch.float64, device=device),
        torch.as_tensor(packed_obs, dtype=torch.bool, device=device),
        torch.as_tensor(packed_times, dtype=parameter.dtype, device=device),
        torch.as_tensor(valid, dtype=torch.bool, device=device),
    )
    ratio_cache_tensors = {
        'ratios': torch.as_tensor(packed_ratios, dtype=torch.float64, device=device),
        'support': torch.as_tensor(packed_support, dtype=torch.bool, device=device),
        'reference': torch.as_tensor(packed_ref, dtype=torch.long, device=device),
    }
    return tensors, ratio_cache_tensors, indices, perf_counter() - t0


def _visible_complete_other(rb_view):
    """Exact visible Other proportion on rows with all targets observed (independent of H)."""
    complete = rb_view.observed_targets.all(axis=1)
    other = np.full(len(complete), np.nan, dtype=np.float64)
    if complete.any():
        totals = np.asarray(rb_view.view.data.totals[complete], dtype=np.float64)
        sums = np.asarray(rb_view.view.data.counts[complete], dtype=np.float64).sum(axis=1)
        other[complete] = np.minimum(np.maximum(totals - sums, 0.0) / totals, 1.0)
    return complete, other


def observed_proposal_loss(proposals, observed_targets, labels, *,
                           complete_other_mask=None, other_labels=None):
    """Pre-restoration proportion MSE over observed targets O (and optionally complete-row Other)."""
    import torch
    if (proposals.ndim != 2 or observed_targets.ndim != 2 or labels.ndim != 2
            or proposals.shape[0] != observed_targets.shape[0]
            or proposals.shape[1] != observed_targets.shape[1] + 1
            or observed_targets.shape != labels.shape
            or observed_targets.dtype != torch.bool):
        raise BaselineInputError('v1 loss: invalid proposals, O mask, or labels shape/dtype')
    if not observed_targets.any():
        raise InsufficientDataError('v1 loss: nonempty O required',
                                    context={'reason': 'insufficient_observed_labels'})
    if not torch.isfinite(proposals).all() or (proposals < 0).any():
        raise NumericalError('v1 loss: proposals must be finite and nonnegative')
    truth = labels.to(torch.float64)[observed_targets]
    if not torch.isfinite(truth).all() or (truth < 0).any() or (truth > 1).any():
        raise BaselineInputError('v1 loss: observed labels must be finite proportions in [0, 1]')
    err = proposals[:, :-1].to(torch.float64)[observed_targets] - truth
    if complete_other_mask is not None:
        if (other_labels is None or complete_other_mask.shape != (proposals.shape[0],)
                or complete_other_mask.dtype != torch.bool
                or other_labels.shape != (proposals.shape[0],)):
            raise BaselineInputError('v1 loss: invalid complete_other_mask or other_labels')
        if complete_other_mask.any():
            other_truth = other_labels.to(torch.float64)[complete_other_mask]
            if not torch.isfinite(other_truth).all() or (other_truth < 0).any() or (other_truth > 1).any():
                raise BaselineInputError('v1 loss: complete-row Other labels must be finite in [0, 1]')
            other_err = proposals[:, -1].to(torch.float64)[complete_other_mask] - other_truth
            err = torch.cat((err, other_err), dim=0)
    return err.square().mean()


def _predict_row_blind_proposals_from_packed(network, tensors, rc_tensors, indices, metadata, *, batch_size=8):
    """Evaluate all real rows at ONE frozen weight snapshot (eval/no_grad), returning N x (D+1) float64."""
    import torch
    z_full, observed, times, valid = tensors
    packed = np.zeros(z_full.shape, dtype=np.float64)
    t_eval = perf_counter()
    network.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            end = start + batch_size
            rc_batch = {k: v[start:end] for k, v in rc_tensors.items()}
            args = (z_full[start:end], observed[start:end], times[start:end], valid[start:end])
            if metadata is None:
                p = network(*args, ratio_cache=rc_batch)
            else:
                p = network(*args, {k: v[start:end] for k, v in metadata.items()}, ratio_cache=rc_batch)
            packed[start:end] = p.to(torch.float64).cpu().numpy()
    eval_seconds = perf_counter() - t_eval
    proposals = unpack_sequences(packed, indices)
    if not np.isfinite(proposals).all() or (proposals < 0).any():
        raise NumericalError('row_blind_v1 evaluate: non-finite or negative proposals',
                             context={'stage': 'evaluate'})
    return proposals, eval_seconds


def predict_row_blind_proposals(network, rb_view, *, counts=None, batch_size=8):
    """Build full Z for counts, run frozen eval over all rows, return (proposals, full_z_s, eval_s)."""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise BaselineInputError('predict: batch_size must be a positive integer')
    tensors, rc_tensors, indices, full_z_s = _row_blind_network_inputs(network, rb_view, counts=counts)
    metadata = _metadata_inputs(network, rb_view.view.data)
    proposals, eval_s = _predict_row_blind_proposals_from_packed(
        network, tensors, rc_tensors, indices, metadata, batch_size=batch_size)
    return proposals, full_z_s, eval_s


def _evaluate_row_blind_snapshot(network, rb_view, x_previous, *, batch_size=8, obs_tol=1e-4, missing_tol=1e-4,
                                 packed_inputs=None, metadata=None):
    """Evaluate all rows at one frozen weight snapshot; measure E_obs pre-restore and Delta on M."""
    if packed_inputs is None:
        proposals, full_z_s, eval_s = predict_row_blind_proposals(
            network, rb_view, counts=x_previous, batch_size=batch_size)
    else:
        tensors, rc_tensors, indices = packed_inputs
        full_z_s = 0.0
        proposals, eval_s = _predict_row_blind_proposals_from_packed(
            network, tensors, rc_tensors, indices, metadata, batch_size=batch_size)
    obs = rb_view.observed_targets
    miss = rb_view.missing_targets
    e_obs = float(np.abs(proposals[:, :-1][obs] - rb_view.labels[obs]).max())
    if not np.isfinite(e_obs):
        raise NumericalError('row_blind_v1 evaluate: non-finite E_obs', context={'stage': 'evaluate'})
    t_restore = perf_counter()
    nothing = np.zeros(rb_view.view.data.counts.shape, dtype=bool)
    x_candidate = restore_counts(rb_view.view.data, proposals * rb_view.view.data.totals[:, None], nothing)
    check_completed(rb_view.view.data, x_candidate, nothing)
    restore_s = perf_counter() - t_restore
    delta_missing = float((np.abs(x_candidate - x_previous) / rb_view.view.data.totals[:, None])[miss].max())
    if not np.isfinite(delta_missing):
        raise NumericalError('row_blind_v1 evaluate: non-finite Delta', context={'stage': 'evaluate'})
    obs_ok = bool(e_obs <= obs_tol)
    missing_ok = bool(delta_missing <= missing_tol)
    converged = bool(obs_ok and missing_ok)
    return x_candidate, e_obs, delta_missing, obs_ok, missing_ok, converged, full_z_s, eval_s, restore_s


def fit_row_blind_v1(network, rb_view, *, max_epochs=50, max_updates=None, batch_size=8,
                     learning_rate=1e-3, obs_tol=1e-4, missing_tol=1e-4,
                     supervise_complete_other=False, lr_schedule='constant',
                     weight_decay=0.0, grad_clip=None, eval_every=1):
    """Single-run capped training with one continuous Adam optimizer (approved 2026-12-10).

    No nested outer training. Returns (completed_counts, result_info, optimizer).
    """
    import torch
    for name, value in (('max_epochs', max_epochs), ('batch_size', batch_size), ('eval_every', eval_every)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise BaselineInputError(f'row_blind_v1: {name} must be a positive integer')
    if max_updates is not None and (not isinstance(max_updates, int) or isinstance(max_updates, bool) or max_updates < 1):
        raise BaselineInputError('row_blind_v1: max_updates must be None or a positive integer')
    for name, value in (('learning_rate', learning_rate), ('obs_tol', obs_tol),
                        ('missing_tol', missing_tol), ('weight_decay', weight_decay)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value):
            raise BaselineInputError(f'row_blind_v1: {name} must be finite')
    if learning_rate <= 0 or obs_tol < 0 or missing_tol < 0 or weight_decay < 0:
        raise BaselineInputError('row_blind_v1: learning_rate > 0 and nonnegative tolerances/weight_decay required')
    if not isinstance(supervise_complete_other, bool):
        raise BaselineInputError('row_blind_v1: supervise_complete_other must be boolean')
    if lr_schedule not in ('constant', 'cosine'):
        raise BaselineInputError("row_blind_v1: lr_schedule must be 'constant' or 'cosine'")
    if grad_clip is not None and (not isinstance(grad_clip, (int, float)) or isinstance(grad_clip, bool)
                                  or not np.isfinite(grad_clip) or grad_clip <= 0):
        raise BaselineInputError('row_blind_v1: grad_clip must be None or a finite positive number')

    total_start = perf_counter()
    num_entities = len(set(rb_view.view.data.entities))
    max_updates_effective = (
        max_epochs * math.ceil(num_entities / batch_size) if max_updates is None else max_updates
    )
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate, weight_decay=float(weight_decay))
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_updates_effective, eta_min=float(learning_rate) * 0.01
        )
        if lr_schedule == 'cosine' else None
    )
    complete_other_mask_all, other_labels_all = (
        _visible_complete_other(rb_view) if supervise_complete_other else (None, None)
    )
    metadata = _metadata_inputs(network, rb_view.view.data)
    device = next(network.parameters()).device

    timings = {
        'initialize_seconds': float(rb_view.timings.get('initialize_seconds', 0.0)),
        'cache_seconds': float(rb_view.timings.get('cache_seconds', 0.0)),
        'full_z_seconds': 0.0,
        'train_seconds': 0.0,
        'evaluate_seconds': 0.0,
        'restore_seconds': 0.0,
        'total_seconds': 0.0,
    }
    history = []
    steps = 0
    epochs = 0.0
    full_epochs_completed = 0
    full_evaluations = 0
    hit_update_cap = False

    # Initial evaluation on all real rows with initial weights (loss=None, steps=0, epoch=0).
    step_start = perf_counter()
    x_previous = rb_view.view.counts.copy()
    stage = 'initial_evaluate'
    try:
        (x_candidate, e_obs, delta_missing, obs_ok, missing_ok, converged,
         fz_s, ev_s, rs_s) = _evaluate_row_blind_snapshot(
            network, rb_view, x_previous, batch_size=batch_size,
            obs_tol=obs_tol, missing_tol=missing_tol,
        )
    except BaselineError as exc:
        raise exc.add_context(stage=stage, epoch=0, step=0)
    except (ValueError, RuntimeError) as exc:
        raise NumericalError(f'row_blind_v1 {stage}: {exc}', context={'stage': stage, 'epoch': 0, 'step': 0}) from exc
    full_evaluations += 1
    timings['full_z_seconds'] += fz_s
    timings['evaluate_seconds'] += ev_s
    timings['restore_seconds'] += rs_s
    history.append({
        'eval_index': 0,
        'epoch': 0.0,
        'partial_epoch': False,
        'steps': 0,
        'loss': None,
        'e_obs': e_obs,
        'delta_missing': delta_missing,
        'obs_ok': obs_ok,
        'missing_ok': missing_ok,
        'converged': converged,
        'confirmation_only': False,
        'seconds': perf_counter() - step_start,
    })

    # Single continuous training loop while E_obs > obs_tol and budgets remain.
    packed_cache = None
    while (not obs_ok) and (full_epochs_completed < max_epochs) and (steps < max_updates_effective):
        epoch_start = perf_counter()
        next_epoch_num = full_epochs_completed + 1
        stage = 'full_z'
        try:
            if packed_cache is None:
                x_previous = x_candidate
                tensors, rc_tensors, indices, fz_s = _row_blind_network_inputs(
                    network, rb_view, counts=x_previous)
                timings['full_z_seconds'] += fz_s
                z_full, observed, times, valid = tensors
                nonempty_batches = []
                for start in range(0, len(indices), batch_size):
                    end = start + batch_size
                    rows = indices[start:end][indices[start:end] >= 0]
                    o_batch = rb_view.observed_targets[rows]
                    if o_batch.any():
                        nonempty_batches.append((start, end, rows, o_batch))
                if not nonempty_batches:
                    raise InsufficientDataError('row_blind_v1: insufficient_observed_labels',
                                                context={'reason': 'insufficient_observed_labels'})
                packed_cache = (tensors, rc_tensors, indices, nonempty_batches)
            else:
                tensors, rc_tensors, indices, nonempty_batches = packed_cache
                z_full, observed, times, valid = tensors

            stage = 'train'
            t_train = perf_counter()
            network.train()
            loss_weighted_sum = 0.0
            labels_seen = 0
            batches_done = 0
            for start, end, rows, o_batch in nonempty_batches:
                if steps >= max_updates_effective:
                    hit_update_cap = True
                    break
                optimizer.zero_grad(set_to_none=True)
                rc_batch = {k: v[start:end] for k, v in rc_tensors.items()}
                args = (z_full[start:end], observed[start:end], times[start:end], valid[start:end])
                if metadata is None:
                    proposals = network(*args, ratio_cache=rc_batch)
                else:
                    proposals = network(*args, {k: v[start:end] for k, v in metadata.items()}, ratio_cache=rc_batch)
                proposals_real = proposals[valid[start:end]]
                if complete_other_mask_all is not None:
                    other_mask_b = complete_other_mask_all[rows]
                    loss = observed_proposal_loss(
                        proposals_real,
                        torch.as_tensor(o_batch, device=device),
                        torch.as_tensor(rb_view.labels[rows], dtype=torch.float64, device=device),
                        complete_other_mask=torch.as_tensor(other_mask_b, device=device),
                        other_labels=torch.as_tensor(other_labels_all[rows], dtype=torch.float64, device=device),
                    )
                    n_lab = int(o_batch.sum()) + int(other_mask_b.sum())
                else:
                    loss = observed_proposal_loss(
                        proposals_real,
                        torch.as_tensor(o_batch, device=device),
                        torch.as_tensor(rb_view.labels[rows], dtype=torch.float64, device=device),
                    )
                    n_lab = int(o_batch.sum())
                if not torch.isfinite(loss):
                    raise NumericalError('row_blind_v1 train: non-finite loss',
                                         context={'stage': 'train', 'epoch': next_epoch_num, 'step': steps + 1})
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in network.parameters()):
                    raise NumericalError('row_blind_v1 train: non-finite gradient',
                                         context={'stage': 'train', 'epoch': next_epoch_num, 'step': steps + 1})
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(network.parameters(), float(grad_clip))
                optimizer.step()
                if any(not torch.isfinite(p).all() for p in network.parameters()):
                    raise NumericalError('row_blind_v1 train: non-finite weights after optimizer step',
                                         context={'stage': 'train', 'epoch': next_epoch_num, 'step': steps + 1})
                if scheduler is not None:
                    scheduler.step()
                loss_weighted_sum += float(loss.detach()) * n_lab
                labels_seen += n_lab
                steps += 1
                batches_done += 1
            timings['train_seconds'] += perf_counter() - t_train

            partial_epoch = batches_done < len(nonempty_batches)
            if partial_epoch:
                epochs = full_epochs_completed + (batches_done / len(nonempty_batches))
                hit_update_cap = True
            else:
                full_epochs_completed += 1
                epochs = float(full_epochs_completed)
            mean_loss = float(loss_weighted_sum / labels_seen)

            should_eval = (
                partial_epoch
                or (full_epochs_completed % eval_every == 0)
                or (full_epochs_completed >= max_epochs)
                or (steps >= max_updates_effective)
            )
            if not should_eval:
                continue

            stage = 'evaluate'
            (x_candidate, e_obs, delta_missing, obs_ok, missing_ok, converged,
             _, ev_s, rs_s) = _evaluate_row_blind_snapshot(
                network, rb_view, x_previous, batch_size=batch_size,
                obs_tol=obs_tol, missing_tol=missing_tol,
                packed_inputs=(tensors, rc_tensors, indices), metadata=metadata,
            )
            packed_cache = None
            full_evaluations += 1
            timings['evaluate_seconds'] += ev_s
            timings['restore_seconds'] += rs_s
        except BaselineError as exc:
            raise exc.add_context(stage=exc.context.get('stage', stage), epoch=next_epoch_num, step=steps)
        except (ValueError, RuntimeError) as exc:
            raise NumericalError(f'row_blind_v1 {stage}: {exc}',
                                 context={'stage': stage, 'epoch': next_epoch_num, 'step': steps}) from exc

        history.append({
            'eval_index': len(history),
            'epoch': epochs,
            'partial_epoch': partial_epoch,
            'steps': steps,
            'loss': mean_loss,
            'e_obs': e_obs,
            'delta_missing': delta_missing,
            'obs_ok': obs_ok,
            'missing_ok': missing_ok,
            'converged': converged,
            'confirmation_only': False,
            'seconds': perf_counter() - epoch_start,
        })

    # If obs_ok is met but missing_ok is not, run exactly ONE frozen-weight confirmation pass (no Adam step).
    confirmation_only = False
    if obs_ok and not missing_ok:
        conf_start = perf_counter()
        x_previous = x_candidate
        stage = 'confirmation_evaluate'
        try:
            (x_candidate, e_obs, delta_missing, obs_ok, missing_ok, converged,
             fz_s, ev_s, rs_s) = _evaluate_row_blind_snapshot(
                network, rb_view, x_previous, batch_size=batch_size,
                obs_tol=obs_tol, missing_tol=missing_tol,
            )
        except BaselineError as exc:
            raise exc.add_context(stage=stage, epoch=epochs, step=steps)
        except (ValueError, RuntimeError) as exc:
            raise NumericalError(f'row_blind_v1 {stage}: {exc}',
                                 context={'stage': stage, 'epoch': epochs, 'step': steps}) from exc
        full_evaluations += 1
        confirmation_only = True
        timings['full_z_seconds'] += fz_s
        timings['evaluate_seconds'] += ev_s
        timings['restore_seconds'] += rs_s
        history.append({
            'eval_index': len(history),
            'epoch': epochs,
            'partial_epoch': False,
            'steps': steps,
            'loss': None,
            'e_obs': e_obs,
            'delta_missing': delta_missing,
            'obs_ok': obs_ok,
            'missing_ok': missing_ok,
            'converged': converged,
            'confirmation_only': True,
            'seconds': perf_counter() - conf_start,
        })

    if obs_ok and missing_ok:
        termination_reason = 'both_tolerances'
        converged = True
    elif confirmation_only:
        termination_reason = 'confirmation_not_stable'
        converged = False
    elif hit_update_cap or (steps >= max_updates_effective and full_epochs_completed < max_epochs):
        termination_reason = 'update_cap'
        converged = False
    else:
        termination_reason = 'epoch_cap'
        converged = False

    nothing = np.zeros(x_candidate.shape, dtype=bool)
    check_completed(rb_view.view.data, x_candidate, nothing)
    rb_view.view.counts = x_candidate.copy()
    timings['total_seconds'] = (
        timings['initialize_seconds'] + timings['cache_seconds'] + (perf_counter() - total_start)
    )
    param_count = int(sum(p.numel() for p in network.parameters()))
    result = {
        'output_status': 'completed',
        'converged': converged,
        'obs_ok': obs_ok,
        'missing_ok': missing_ok,
        'e_obs': e_obs,
        'delta_missing': delta_missing,
        'obs_tol': float(obs_tol),
        'missing_tol': float(missing_tol),
        'termination_reason': termination_reason,
        'confirmation_only': confirmation_only,
        'epochs': epochs,
        'steps': steps,
        'iterations': len(history),
        'full_evaluations': full_evaluations,
        'observed_labels': int(rb_view.observed_targets.sum()),
        'complete_other_labels': int(complete_other_mask_all.sum()) if complete_other_mask_all is not None else 0,
        'missing_cells': int(rb_view.missing_targets.sum()),
        'positive_endpoints': int(rb_view.positive_support.sum()),
        'max_epochs': max_epochs,
        'max_updates': max_updates_effective,
        'supervise_complete_other': supervise_complete_other,
        'lr_schedule': lr_schedule,
        'weight_decay': float(weight_decay),
        'grad_clip': None if grad_clip is None else float(grad_clip),
        'eval_every': eval_every,
        'final_lr': float(optimizer.param_groups[0]['lr']),
        'parameter_count': param_count,
        'torch_num_threads': int(torch.get_num_threads()),
        'timings': timings,
        'history': history,
    }
    return x_candidate.copy(), result, optimizer


class RowBlindV1Model:
    """Row-blind attention v1 orchestrator (single-run capped, no Q, no outer loop).

    Configuration and prepare() stay torch-free.
    """
    def __init__(self, *, init_k=3, channels=32, heads=4, max_epochs=50, max_updates=None,
                 batch_size=8, learning_rate=1e-3, obs_tol=1e-4, missing_tol=1e-4,
                 seed=0, device='cpu', metadata=True, metadata_location=False,
                 supervise_complete_other=False, lr_schedule='constant',
                 weight_decay=0.0, grad_clip=None, eval_every=1):
        integers = {'init_k': init_k, 'channels': channels, 'heads': heads,
                    'max_epochs': max_epochs, 'batch_size': batch_size, 'eval_every': eval_every}
        for name, value in integers.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise BaselineInputError(f'row_blind_v1: {name} must be a positive integer')
        if max_updates is not None and (not isinstance(max_updates, int) or isinstance(max_updates, bool) or max_updates < 1):
            raise BaselineInputError('row_blind_v1: max_updates must be None or a positive integer')
        if channels < 2 or channels % 2 or channels % heads:
            raise BaselineInputError('row_blind_v1: channels must be even and divisible by heads')
        for name, value in (('learning_rate', learning_rate), ('obs_tol', obs_tol),
                            ('missing_tol', missing_tol), ('weight_decay', weight_decay)):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value):
                raise BaselineInputError(f'row_blind_v1: {name} must be a finite number')
        if learning_rate <= 0 or obs_tol < 0 or missing_tol < 0 or weight_decay < 0:
            raise BaselineInputError('row_blind_v1: learning_rate > 0, obs_tol >= 0, missing_tol >= 0, weight_decay >= 0 required')
        if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**63:
            raise BaselineInputError('row_blind_v1: seed must be an integer in [0, 2**63)')
        if device != 'cpu':
            raise BaselineInputError('row_blind_v1: this version supports device="cpu" only')
        if not isinstance(metadata, bool) or not isinstance(metadata_location, bool):
            raise BaselineInputError('row_blind_v1: metadata flags must be boolean')
        if metadata_location:
            raise BaselineInputError('row_blind_v1: metadata_location must be False (no location/ID embedding)')
        if not isinstance(supervise_complete_other, bool):
            raise BaselineInputError('row_blind_v1: supervise_complete_other must be boolean')
        if lr_schedule not in ('constant', 'cosine'):
            raise BaselineInputError("row_blind_v1: lr_schedule must be 'constant' or 'cosine'")
        if grad_clip is not None and (not isinstance(grad_clip, (int, float)) or isinstance(grad_clip, bool)
                                      or not np.isfinite(grad_clip) or grad_clip <= 0):
            raise BaselineInputError('row_blind_v1: grad_clip must be None or a finite positive number')
        self.init_k, self.channels, self.heads = init_k, channels, heads
        self.max_epochs, self.max_updates, self.batch_size = max_epochs, max_updates, batch_size
        self.learning_rate, self.obs_tol, self.missing_tol = float(learning_rate), float(obs_tol), float(missing_tol)
        self.seed, self.device = seed, device
        self.metadata, self.metadata_location = metadata, metadata_location
        self.supervise_complete_other = supervise_complete_other
        self.lr_schedule = lr_schedule
        self.weight_decay = float(weight_decay)
        self.grad_clip = None if grad_clip is None else float(grad_clip)
        self.eval_every = eval_every
        self.network_, self.optimizer_, self.info_ = None, None, {}

    def _fit_metadata(self, data):
        if not self.metadata:
            return None
        if data.metadata is None:
            raise BaselineInputError('metadata: static entity records required')
        fields = ['continent', 'classification', 'group']
        try:
            records = [data.metadata[entity] for entity in sorted(set(data.entities))]
            vocabularies = {field: {label: i for i, label in enumerate(sorted({row[field] for row in records}))}
                            for field in fields}
            ages = np.array([row['median_age'] for row in records], dtype=float)
        except (KeyError, TypeError, ValueError) as exc:
            raise BaselineInputError(f'metadata: invalid entity records: {exc}') from exc
        mean, sd = float(ages.mean()), float(ages.std())
        if not np.isfinite(ages).all() or not np.isfinite(mean) or not np.isfinite(sd) or sd <= 0:
            raise BaselineInputError('metadata: finite ages and positive sd required')
        return {'vocabularies': vocabularies, 'age_mean': mean, 'age_sd': sd}

    def prepare(self, data, hidden=None):
        """Torch-free stage boundary: scrub H, freeze O/M/P/y, initialize once, build ratio cache."""
        return prepare_row_blind_view(data, hidden, init_k=self.init_k)

    def impute(self, data, hidden=None, *, initial=None):
        # Reset on EVERY call, including a failed refit: never expose stale weights/state.
        self.network_ = None
        self.optimizer_ = None
        stabilized = (
            self.supervise_complete_other or self.lr_schedule != 'constant'
            or self.weight_decay > 0.0 or self.grad_clip is not None or self.eval_every > 1
        )
        self.info_ = {
            'method': ROW_BLIND_V1_METHOD,
            'config_version': ROW_BLIND_V1_1_CONFIG_VERSION if stabilized else ROW_BLIND_V1_CONFIG_VERSION,
            'lifecycle': ROW_BLIND_V1_LIFECYCLE,
            'budget_policy': 'R2',
            'output_status': 'failed',
            'seed': self.seed,
            'device': self.device,
            'trained': False,
            'iterations': 0,
            'epochs': 0.0,
            'steps': 0,
            'full_evaluations': 0,
            'converged': None,
            'obs_ok': None,
            'missing_ok': None,
            'e_obs': None,
            'delta_missing': None,
            'obs_tol': self.obs_tol,
            'missing_tol': self.missing_tol,
            'confirmation_only': False,
            'history': [],
        }
        stage = 'input'
        try:
            _time_values(data)
            metadata_spec = self._fit_metadata(data)
            if metadata_spec is not None:
                self.info_['metadata'] = metadata_spec
            if hidden is None:
                hidden = np.zeros(data.counts.shape, dtype=bool)
            values = model_input(data, hidden)
            if np.isfinite(values[:, :-1]).all():
                completed = data.counts.copy()
                check_completed(data, completed, hidden)
                self.info_.update(output_status='completed', termination_reason='no_missing', converged=None)
                return completed
            stage = 'initialize'
            if initial is None:
                rb_view = self.prepare(data, hidden)
            else:
                if not isinstance(initial, RowBlindView):
                    raise BaselineInputError('row_blind_v1: initial state must be a RowBlindView')
                # Validate supplied RowBlindView against the current case (scrubbed visible data).
                observed_all = np.isfinite(values)
                visible = _visible_data(data, observed_all)
                obs = np.isfinite(visible.counts)
                pos = obs & (visible.counts > 0)
                if not np.array_equal(initial.observed_targets, obs) or not np.array_equal(initial.positive_support, pos):
                    raise BaselineInputError('row_blind_v1: supplied initial view masks do not match input case')
                validate_ratio_cache(initial.view, initial.cache, observed_targets=obs, positive_support=pos)
                expected_key = _ratio_cache_key(visible, obs, pos, initial.view.delta)
                if initial.cache.case_key != expected_key:
                    raise BaselineInputError('row_blind_v1: supplied initial view does not match input case')
                # Work on a fresh mutable counts copy so repeated calls cannot mutate caller state.
                rb_view = replace(initial, view=replace(initial.view, counts=initial.view.counts.copy()))
            stage = 'torch_setup'
            try:
                import torch
                from .network import RowBlindCompositionNet
            except (ImportError, OSError) as exc:
                raise BaselineInputError('row_blind_v1 requires extra main: uv sync --frozen --extra main --extra test; '
                                         f'original import error: {exc}') from exc
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.seed)
                args = (len(data.targets) + 1, self.channels, self.heads)
                network = (RowBlindCompositionNet(*args) if metadata_spec is None else
                           RowBlindCompositionNet(*args, metadata_spec=metadata_spec))
            stage = 'fit'
            completed, result, optimizer = fit_row_blind_v1(
                network, rb_view,
                max_epochs=self.max_epochs,
                max_updates=self.max_updates,
                batch_size=self.batch_size,
                learning_rate=self.learning_rate,
                obs_tol=self.obs_tol,
                missing_tol=self.missing_tol,
                supervise_complete_other=self.supervise_complete_other,
                lr_schedule=self.lr_schedule,
                weight_decay=self.weight_decay,
                grad_clip=self.grad_clip,
                eval_every=self.eval_every,
            )
            check_completed(data, completed, hidden)
            self.network_ = network
            self.optimizer_ = optimizer
            self.info_.update(
                result,
                trained=True,
                delta_inference=float(rb_view.view.delta),
                cache_key=rb_view.cache.case_key,
                cache_version=rb_view.cache.version,
                support_diagnostics=support_diagnostics(rb_view.view.data, rb_view.cache),
            )
            return completed
        except BaselineError as exc:
            self.info_.update(output_status='failed', termination_reason='failed', error=str(exc))
            raise exc.add_context(stage=exc.context.get('stage', stage))
        except (ValueError, RuntimeError) as exc:
            self.info_.update(output_status='failed', termination_reason='failed', error=str(exc))
            raise NumericalError(f'row_blind_v1 {stage}: {exc}', context={'stage': stage}) from exc


def row_blind_initial_arrays(initial):
    """Numeric/fixed-string-only NPZ payload for row-blind v1; no Q, no CSV truth, no pickle."""
    version_arr = np.array(ROW_BLIND_V1_CONFIG_VERSION)
    if initial is None:
        return {'payload_version': version_arr, 'no_missing': np.array(True)}
    if not isinstance(initial, RowBlindView):
        raise BaselineInputError('row_blind_v1 initial artifact: expected RowBlindView or None')
    return {
        'payload_version': version_arr,
        'cache_version': np.array(initial.cache.version),
        'clr_formula': np.array(initial.cache.clr_formula),
        'case_key': np.array(initial.cache.case_key),
        'no_missing': np.array(False),
        'inference': initial.view.counts,
        'observed_targets': initial.observed_targets,
        'positive_support': initial.positive_support,
        'labels': initial.labels,
        'ratios': initial.cache.ratios,
        'support': initial.cache.support,
        'reference': initial.cache.reference,
        'row_has_context': initial.cache.row_has_context,
        'delta_inference': np.array(initial.view.delta, dtype=np.float64),
    }


def _read_scalar_str(arrays, key):
    arr = arrays.get(key)
    if arr is None or arr.shape != () or arr.dtype.kind not in ('U', 'S'):
        raise BaselineInputError(f'row_blind_v1 initial artifact: invalid {key}')
    val = arr.item()
    return val.decode('utf-8') if isinstance(val, bytes) else str(val)


def row_blind_initial_from_arrays(data, hidden, arrays, model=None):
    """Validate saved row-blind v1 initial state without re-running initializer; reject Q payloads."""
    _time_values(data)
    if any(k in arrays for k in ('q', 'training', 'delta_training')):
        raise BaselineInputError('row_blind_v1 initial artifact: Q-based payload rejected')
    payload_version = _read_scalar_str(arrays, 'payload_version')
    if payload_version != ROW_BLIND_V1_CONFIG_VERSION:
        raise BaselineInputError(f'row_blind_v1 initial artifact: incompatible payload_version {payload_version!r}')
    values = model_input(data, hidden)
    no_missing = np.isfinite(values[:, :-1]).all()
    flag = arrays.get('no_missing')
    if flag is None or flag.shape != () or flag.dtype != bool or bool(flag) != no_missing:
        raise BaselineInputError('row_blind_v1 initial artifact: invalid no_missing flag')
    if no_missing:
        if set(arrays) != {'payload_version', 'no_missing'}:
            raise BaselineInputError('row_blind_v1 initial artifact: unexpected no_missing payload')
        return None
    expected_keys = {
        'payload_version', 'cache_version', 'clr_formula', 'case_key', 'no_missing',
        'inference', 'observed_targets', 'positive_support', 'labels',
        'ratios', 'support', 'reference', 'row_has_context', 'delta_inference',
    }
    if set(arrays) != expected_keys:
        raise BaselineInputError('row_blind_v1 initial artifact: missing or unexpected arrays')
    observed_all = np.isfinite(values)
    visible = _visible_data(data, observed_all)
    obs = np.isfinite(visible.counts)
    miss = ~obs
    if not obs.any():
        raise InsufficientDataError('row_blind_v1: insufficient_observed_labels',
                                    context={'reason': 'insufficient_observed_labels'})
    pos = obs & (visible.counts > 0)
    _validate_positive_proportions(visible.counts, visible.totals, pos)
    if (arrays['observed_targets'].dtype != bool or not np.array_equal(arrays['observed_targets'], obs)
            or arrays['positive_support'].dtype != bool or not np.array_equal(arrays['positive_support'], pos)):
        raise BaselineInputError('row_blind_v1 initial artifact: O/P masks do not match input case')
    expected_labels = np.full(visible.counts.shape, np.nan, dtype=np.float64)
    expected_labels[obs] = np.minimum(
        (np.asarray(visible.counts, dtype=np.float64) / np.asarray(visible.totals, dtype=np.float64)[:, None])[obs],
        1.0,
    )
    if not np.array_equal(arrays['labels'], expected_labels, equal_nan=True):
        raise BaselineInputError('row_blind_v1 initial artifact: labels do not match visible O')
    positives = values[observed_all & (values > 0)]
    if not len(positives):
        raise InsufficientDataError('row_blind_v1 initial artifact: no visible positive proportion for CLR')
    expected_delta = float(positives.min() / 2)
    delta = arrays['delta_inference']
    if delta.shape != () or not np.isfinite(delta) or float(delta) != expected_delta:
        raise BaselineInputError('row_blind_v1 initial artifact: incompatible CLR delta')
    counts = arrays['inference']
    check_completed(visible, counts, np.zeros(data.counts.shape, dtype=bool))
    view = InitialView(visible, counts.copy(), observed_all, expected_delta)
    cache = RatioContextCache(
        ratios=_freeze_array(np.asarray(arrays['ratios'])),
        support=_freeze_array(np.asarray(arrays['support'])),
        reference=_freeze_array(np.asarray(arrays['reference'])),
        row_has_context=_freeze_array(np.asarray(arrays['row_has_context'])),
        case_key=_read_scalar_str(arrays, 'case_key'),
        version=_read_scalar_str(arrays, 'cache_version'),
        clr_formula=_read_scalar_str(arrays, 'clr_formula'),
        delta=expected_delta,
    )
    validate_ratio_cache(view, cache, observed_targets=obs, positive_support=pos)
    z_init = clr_features(view, view.counts)
    expected_ratios, _, _, _ = compute_ratios_from_full_z(z_init, pos)
    if not np.allclose(cache.ratios, expected_ratios, atol=1e-12, rtol=0.0):
        raise BaselineInputError('row_blind_v1 initial artifact: cached ratios disagree with full CLR')
    return RowBlindView(
        view=view,
        observed_targets=_freeze_array(obs),
        missing_targets=_freeze_array(miss),
        positive_support=_freeze_array(pos),
        labels=_freeze_array(expected_labels),
        cache=cache,
        timings={'initialize_seconds': 0.0, 'cache_seconds': 0.0},
    )
