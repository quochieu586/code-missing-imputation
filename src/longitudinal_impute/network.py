"""Small direct-composition network; no data loading or training loop."""
import math
import torch
from torch import nn


class CompositionNet(nn.Module):
    def __init__(self, components, channels=32, heads=4, *, metadata_spec=None):
        super().__init__()
        if (not isinstance(components, int) or isinstance(components, bool) or components < 2
                or not isinstance(channels, int) or isinstance(channels, bool) or channels < 2
                or not isinstance(heads, int) or isinstance(heads, bool) or heads < 1
                or channels % 2 or channels % heads):
            raise ValueError('components >= 2; channels must be positive, even and divisible by heads')
        self.components = components
        self.input = nn.Linear(2, channels)
        self.feature = nn.Embedding(components, channels)
        self.register_buffer('frequencies', torch.exp(
            -math.log(10000.) * torch.arange(channels // 2) / (channels // 2)))
        self.temporal = nn.MultiheadAttention(channels, heads, dropout=0., batch_first=True)
        self.features = nn.MultiheadAttention(channels, heads, dropout=0., batch_first=True)
        self.time_norm = nn.LayerNorm(channels)
        self.feature_norm = nn.LayerNorm(channels)
        self.gate_norm = nn.LayerNorm(channels)
        self.gate = nn.Linear(channels, 2 * channels)
        self.head = nn.Sequential(nn.Linear(channels, channels), nn.ReLU(), nn.Linear(channels, 1))
        self.metadata_spec = metadata_spec
        if metadata_spec is not None:
            self.metadata_embeddings = nn.ModuleDict({
                field: nn.Embedding(len(vocab), channels)
                for field, vocab in metadata_spec['vocabularies'].items()})
            self.metadata_age = nn.Linear(1, channels)

    def forward(self, features, observed_mask, times, valid_steps, metadata=None):
        if (features.ndim != 3 or features.shape[-1] != self.components
                or observed_mask.shape != features.shape or observed_mask.dtype != torch.bool
                or times.shape != features.shape[:2] or valid_steps.shape != times.shape
                or valid_steps.dtype != torch.bool or not features.is_floating_point()):
            raise ValueError('network: invalid shapes, feature dtype or masks')
        b, length, k = features.shape
        if not b or not length or not valid_steps.any(dim=1).all():
            raise ValueError('network: each entity needs at least one valid step')
        if not torch.isfinite(features[valid_steps]).all() or not torch.isfinite(times[valid_steps]).all():
            raise ValueError('network: real features and times must be finite')
        # Padding is removed BEFORE projections/attention, including NaN padding.
        z = features.masked_fill(~valid_steps[..., None], 0.)
        observed = observed_mask & valid_steps[..., None]
        t = times.masked_fill(~valid_steps, 0.)
        phase = t[..., None] * self.frequencies
        time_embedding = torch.cat((phase.sin(), phase.cos()), dim=-1)
        h = self.input(torch.stack((z, observed.to(z.dtype)), dim=-1))
        h = h + self.feature.weight[None, None] + time_embedding[:, :, None]
        if self.metadata_spec is not None:
            expected = set(self.metadata_embeddings) | {'median_age'}
            if not isinstance(metadata, dict) or set(metadata) != expected:
                raise ValueError('network: metadata tensors required')
            age = metadata['median_age']
            if age.shape != (b, 1) or not torch.isfinite(age).all():
                raise ValueError('network: invalid metadata age shape or values')
            m = self.metadata_age(age)
            for field, encoder in self.metadata_embeddings.items():
                codes = metadata[field]
                if (codes.shape != (b,) or codes.dtype != torch.long
                        or (codes < 0).any() or (codes >= encoder.num_embeddings).any()):
                    raise ValueError(f'network: invalid metadata {field}')
                m = m + encoder(codes)
            h = h + m[:, None, None, :]

        # Temporal attention: independent sequences for each entity x component.
        a = self.time_norm(h).permute(0, 2, 1, 3).reshape(b * k, length, -1)
        padding = (~valid_steps)[:, None, :].expand(b, k, length).reshape(b * k, length)
        a = self.temporal(a, a, a, key_padding_mask=padding, need_weights=False)[0]
        h = h + a.reshape(b, k, length, -1).permute(0, 2, 1, 3)
        # Feature attention never crosses a timepoint or an entity boundary.
        a = self.feature_norm(h).reshape(b * length, k, -1)
        a = self.features(a, a, a, need_weights=False)[0]
        h = h + a.reshape(b, length, k, -1)
        content, gate = self.gate(self.gate_norm(h)).chunk(2, dim=-1)
        h = h + content.tanh() * gate.sigmoid()
        proposals = self.head(h).squeeze(-1).softmax(dim=-1)
        return proposals.masked_fill(~valid_steps[..., None], 0.)


class RowBlindCompositionNet(nn.Module):
    """Row-blind temporal cross-attention v1 over safe observed-positive logratios.

    Forward accepts the full current CLR tensor Z unchanged (API contract) alongside
    the case-bound ratio cache, but never feeds Z or current-row data into any query,
    key, value, or residual path. Temporal cross-attention reads only pointwise safe
    ratio tokens from other visits (s != t) of the same entity plus one constant zero
    null token. Feature attention, gate, head, and one shared softmax over D+1 logits
    are preserved unchanged.
    """
    ARCH_VERSION = 'row_blind_attention_v1'

    def __init__(self, components, channels=32, heads=4, *, metadata_spec=None):
        super().__init__()
        if (not isinstance(components, int) or isinstance(components, bool) or components < 3
                or not isinstance(channels, int) or isinstance(channels, bool) or channels < 2
                or not isinstance(heads, int) or isinstance(heads, bool) or heads < 1
                or channels % 2 or channels % heads):
            raise ValueError('components >= 3 (D >= 2 plus Other); channels must be positive, even and divisible by heads')
        self.components = components
        self.input = nn.Linear(2, channels)
        self.feature = nn.Embedding(components, channels)
        self.register_buffer('frequencies', torch.exp(
            -math.log(10000.) * torch.arange(channels // 2) / (channels // 2)))
        self.register_buffer('row_blind_v1_schema_version', torch.tensor(1, dtype=torch.int64))
        self.temporal = nn.MultiheadAttention(channels, heads, dropout=0., batch_first=True)
        self.features = nn.MultiheadAttention(channels, heads, dropout=0., batch_first=True)
        self.time_norm = nn.LayerNorm(channels)
        self.feature_norm = nn.LayerNorm(channels)
        self.gate_norm = nn.LayerNorm(channels)
        self.gate = nn.Linear(channels, 2 * channels)
        self.head = nn.Sequential(nn.Linear(channels, channels), nn.ReLU(), nn.Linear(channels, 1))
        self.metadata_spec = metadata_spec
        if metadata_spec is not None:
            self.metadata_embeddings = nn.ModuleDict({
                field: nn.Embedding(len(vocab), channels)
                for field, vocab in metadata_spec['vocabularies'].items()})
            self.metadata_age = nn.Linear(1, channels)

    def forward(self, features, observed_mask, times, valid_steps, metadata=None, *,
                ratio_cache, return_logits=False):
        if (features.ndim != 3 or features.shape[-1] != self.components
                or observed_mask.shape != features.shape or observed_mask.dtype != torch.bool
                or times.shape != features.shape[:2] or valid_steps.shape != times.shape
                or valid_steps.dtype != torch.bool or not features.is_floating_point()):
            raise ValueError('network: invalid shapes, feature dtype or masks')
        b, length, k = features.shape
        d = k - 1
        if not b or not length or not valid_steps.any(dim=1).all():
            raise ValueError('network: each entity needs at least one valid step')
        if not torch.isfinite(features[valid_steps]).all() or not torch.isfinite(times[valid_steps]).all():
            raise ValueError('network: real features and times must be finite')
        if not isinstance(ratio_cache, dict) or not {'ratios', 'support', 'reference'} <= set(ratio_cache):
            raise ValueError('network: ratio_cache dict with ratios, support, reference is required')
        ratios = ratio_cache['ratios']
        support = ratio_cache['support']
        reference = ratio_cache['reference']
        if (ratios.shape != (b, length, d) or not ratios.is_floating_point()
                or support.shape != (b, length, d) or support.dtype != torch.bool
                or reference.shape != (b, length) or reference.dtype not in (
                    torch.int64, torch.int32, torch.int16, torch.int8)):
            raise ValueError('network: invalid ratio_cache shapes or dtypes')

        valid_support = support & valid_steps[..., None]
        if valid_support.any() and not torch.isfinite(ratios[valid_support]).all():
            raise ValueError('network: supported ratios must be finite')
        support_counts = valid_support.sum(dim=-1)
        row_has_support = support_counts > 0
        if ((support_counts == 1).any()):
            raise ValueError('network: supported source rows require at least 2 positive targets')
        if row_has_support.any():
            refs = reference[row_has_support].to(torch.long)
            if (refs < 0).any() or (refs >= d).any():
                raise ValueError('network: invalid reference target index in ratio_cache')
            row_idx = torch.nonzero(row_has_support, as_tuple=False)
            if not valid_support[row_idx[:, 0], row_idx[:, 1], refs].all():
                raise ValueError('network: reference target must belong to row support')

        dtype = self.input.weight.dtype
        device = self.input.weight.device
        c = self.input.out_features

        # Metadata-only query q[b, t, a] = embedding(a) + time(t) + exogenous_metadata(entity).
        # No z, no observed/positivity mask, no totals, no delta, no Other data.
        t = times.masked_fill(~valid_steps, 0.).to(dtype=dtype)
        phase = t[..., None] * self.frequencies
        time_embedding = torch.cat((phase.sin(), phase.cos()), dim=-1)
        q = self.feature.weight[None, None] + time_embedding[:, :, None]

        m = None
        if self.metadata_spec is not None:
            expected = set(self.metadata_embeddings) | {'median_age'}
            if not isinstance(metadata, dict) or set(metadata) != expected:
                raise ValueError('network: metadata tensors required')
            age = metadata['median_age']
            if age.shape != (b, 1) or not torch.isfinite(age).all():
                raise ValueError('network: invalid metadata age shape or values')
            m = self.metadata_age(age.to(dtype=dtype))
            for field, encoder in self.metadata_embeddings.items():
                codes = metadata[field]
                if (codes.shape != (b,) or codes.dtype != torch.long
                        or (codes < 0).any() or (codes >= encoder.num_embeddings).any()):
                    raise ValueError(f'network: invalid metadata {field}')
                m = m + encoder(codes)
            q = q + m[:, None, None, :]

        # Pointwise safe-ratio source tokens for target components 0..D-1.
        # Mask invalid/padded ratios BEFORE casting/projection so NaN padding never enters linear ops.
        safe_v = torch.where(valid_support, ratios, torch.zeros_like(ratios)).to(dtype=dtype)
        valid_indicator = valid_support.to(dtype=dtype)
        val_proj = self.input(torch.stack((safe_v, valid_indicator), dim=-1))
        safe_ref = torch.where(row_has_support, reference.to(torch.long),
                               torch.zeros_like(reference, dtype=torch.long))
        ref_emb = self.feature(safe_ref)
        target_src = (val_proj + self.feature.weight[None, None, :d]
                      + ref_emb[:, :, None, :] + time_embedding[:, :, None, :])
        if m is not None:
            target_src = target_src + m[:, None, None, :]
        target_src = target_src * valid_indicator[..., None]

        # Other (component D) has no ratio source and starts from the constant zero null token.
        other_src = torch.zeros((b, length, 1, c), dtype=dtype, device=device)
        src = torch.cat((target_src, other_src), dim=2)
        src_valid = torch.cat((valid_support, torch.zeros((b, length, 1), dtype=torch.bool, device=device)), dim=2)

        # Temporal cross-attention: independent per entity x component, s != t, plus constant zero null token.
        q_norm = self.time_norm(q).permute(0, 2, 1, 3).reshape(b * k, length, c)
        kv_norm = self.time_norm(src).permute(0, 2, 1, 3).reshape(b * k, length, c)
        null_kv = torch.zeros((b * k, 1, c), dtype=dtype, device=device)
        kv = torch.cat((kv_norm, null_kv), dim=1)

        diag_mask = torch.zeros((length, length + 1), dtype=torch.bool, device=device)
        diag_mask[:, :length] = torch.eye(length, dtype=torch.bool, device=device)
        src_invalid = (~src_valid).permute(0, 2, 1).reshape(b * k, length)
        key_padding_mask = torch.cat(
            (src_invalid, torch.zeros((b * k, 1), dtype=torch.bool, device=device)), dim=1)

        a = self.temporal(q_norm, kv, kv, key_padding_mask=key_padding_mask,
                          attn_mask=diag_mask, need_weights=False)[0]
        # Add temporal result to metadata-only query (never to input z).
        h = q + a.reshape(b, k, length, c).permute(0, 2, 1, 3)

        # Feature attention, residual gate, head, and one shared softmax over D+1 logits.
        a = self.feature_norm(h).reshape(b * length, k, c)
        a = self.features(a, a, a, need_weights=False)[0]
        h = h + a.reshape(b, length, k, c)
        content, gate = self.gate(self.gate_norm(h)).chunk(2, dim=-1)
        h = h + content.tanh() * gate.sigmoid()
        logits = self.head(h).squeeze(-1)
        proposals = logits.softmax(dim=-1)
        if not torch.isfinite(logits[valid_steps]).all() or not torch.isfinite(proposals[valid_steps]).all():
            raise ValueError('network: non-finite logits or proposals')
        proposals = proposals.masked_fill(~valid_steps[..., None], 0.)
        if return_logits:
            return proposals, logits.masked_fill(~valid_steps[..., None], 0.)
        return proposals
