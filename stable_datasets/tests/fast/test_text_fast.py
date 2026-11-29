"""Tests for 1D chunk partial-read pushdown on Tokens and the text.tokens_window_mask fast path."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from stable_datasets.codecs import Chunks
from stable_datasets.fast import (
    TEXT_FAST_ENTRIES,
    FastPathEntry,
    match_text_fast_path,
    match_tokens_window_mask,
    run_text_fast_path,
    tokens_window_mask,
)
from stable_datasets.features import Tokens
from stable_datasets.loading import EpochSampler, PlanLoader, Planner
from stable_datasets.transforms import (
    Compose,
    SpanMask,
    Tokenize,
    TokenMask,
    TokenWindow,
    TruncatePad1D,
    compile_pipeline,
    explain,
)


def _reference_compose_batch(
    pipeline: Compose, batch: dict[str, torch.Tensor], params: list
) -> dict[str, torch.Tensor]:
    b = next(iter(batch.values())).shape[0]
    samples = [{k: v[i] for k, v in batch.items()} for i in range(b)]
    outs = [pipeline.apply(samples[i], params, i) for i in range(b)]
    keys = outs[0].keys()
    return {
        k: torch.stack([o[k] for o in outs], dim=0) if isinstance(outs[0][k], torch.Tensor) else [o[k] for o in outs]
        for k in keys
    }


# ---------------------------------------------------------------------------
# 1. 1D partial-read pushdown for TokenWindow / TruncatePad1D on chunked Tokens
# ---------------------------------------------------------------------------


class TestTokensPartialReadPushdown:
    @pytest.mark.parametrize("dtype", ["uint16", "int32"])
    def test_token_window_reads_only_overlapping_1d_chunks(self, tmp_path, dtype):
        rng = np.random.default_rng(10)
        # 6 long pre-tokenized documents of 16,384 tokens each, chunked into 512-token chunks (32 chunks/doc).
        tok_feat = Tokens(
            dtype=dtype, vocab_size=32000, eos_token_id=2, pad_token_id=0, chunk_size=512, compression="zstd"
        )
        docs = [rng.integers(5, 30000, size=16384, dtype=np.int64).astype(dtype) for _ in range(6)]
        records, source = tok_feat.write_chunk_store(tmp_path / f"tokens_{dtype}.bin", docs)

        chain = Compose(TokenWindow(2048, source="tokens"))
        sampler = EpochSampler(num_samples=len(docs), shuffle=False)
        planner = Planner(Chunks(), records, chain, sampler=sampler)

        fast_loader = PlanLoader(planner, source, batch_size=3, seed=42, key="tokens", reference=False)
        ref_loader = PlanLoader(planner, source, batch_size=3, seed=42, key="tokens", reference=True)

        fast_batches = list(fast_loader)
        ref_batches = list(ref_loader)
        assert len(fast_batches) == 2
        for fb, rb in zip(fast_batches, ref_batches):
            assert fb["tokens"].shape == (3, 1, 2048)
            assert torch.equal(fb["tokens"], rb["tokens"])

        rep_fast = fast_loader.explain(analyze=True, batches=2)
        rep_ref = ref_loader.explain(analyze=True, batches=2)
        assert rep_fast.analyze is not None and rep_ref.analyze is not None
        # Window 2048 inside 16384 touches at most 5 of 32 chunks (~15.6% of chunks & bytes).
        assert rep_fast.analyze.decoded_units < rep_ref.analyze.decoded_units
        assert rep_fast.analyze.bytes_read < rep_ref.analyze.bytes_read
        assert rep_fast.analyze.unit_ratio < 0.20
        assert rep_fast.analyze.byte_ratio < 0.25

    def test_token_window_plus_mlm_and_span_mask_partial_read_equivalence(self, tmp_path):
        rng = np.random.default_rng(21)
        tok_feat = Tokens(dtype="int32", vocab_size=10000, chunk_size=512, compression="zlib")
        docs = [rng.integers(10, 9000, size=8192, dtype=np.int32) for _ in range(4)]
        records, source = tok_feat.write_chunk_store(tmp_path / "tokens_masked.bin", docs)

        for mask_op in (
            TokenMask(mask_token_id=4, mask_ratio=0.15, vocab_size=10000, source="tokens"),
            SpanMask(mask_token_id=4, mask_ratio=0.20, mean_span_length=3.0, vocab_size=10000, source="tokens"),
        ):
            chain = Compose(TokenWindow(1024, source="tokens"), mask_op)
            planner = Planner(Chunks(), records, chain, sampler=EpochSampler(num_samples=len(docs), shuffle=False))

            fast_loader = PlanLoader(planner, source, batch_size=2, seed=7, key="tokens", reference=False)
            ref_loader = PlanLoader(planner, source, batch_size=2, seed=7, key="tokens", reference=True)

            for fb, rb in zip(fast_loader, ref_loader):
                assert fb["tokens"].shape == (2, 1, 1024)
                assert torch.equal(fb["tokens"], rb["tokens"])

            rep_fast = fast_loader.explain(analyze=True, batches=2)
            rep_ref = ref_loader.explain(analyze=True, batches=2)
            assert rep_fast.analyze is not None and rep_ref.analyze is not None
            # 1024 inside 8192 touches at most 3 of 16 chunks (< 25%).
            assert rep_fast.analyze.decoded_units < rep_ref.analyze.decoded_units
            assert rep_fast.analyze.bytes_read < rep_ref.analyze.bytes_read
            assert rep_fast.analyze.unit_ratio < 0.25

    def test_truncate_pad_1d_partial_read_pushdown(self, tmp_path):
        rng = np.random.default_rng(33)
        tok_feat = Tokens(dtype="uint16", vocab_size=20000, chunk_size=256, compression="zstd")
        docs = [rng.integers(5, 19000, size=4096, dtype=np.uint16) for _ in range(4)]
        records, source = tok_feat.write_chunk_store(tmp_path / "tokens_trunc.bin", docs)

        for side in ("right", "left"):
            chain = Compose(TruncatePad1D(512, truncate_side=side, source="tokens"))
            planner = Planner(Chunks(), records, chain, sampler=EpochSampler(num_samples=len(docs), shuffle=False))
            fast_loader = PlanLoader(planner, source, batch_size=2, seed=0, key="tokens", reference=False)
            ref_loader = PlanLoader(planner, source, batch_size=2, seed=0, key="tokens", reference=True)

            for fb, rb in zip(fast_loader, ref_loader):
                assert torch.equal(fb["tokens"], rb["tokens"])

            rep_fast = fast_loader.explain(analyze=True, batches=2)
            assert rep_fast.analyze is not None
            # 512 inside 4096 (chunk_size=256) reads exactly 2 of 16 chunks = 12.5%!
            assert rep_fast.analyze.unit_ratio == pytest.approx(2 / 16)


# ---------------------------------------------------------------------------
# 2. text.tokens_window_mask fast path matching & reference equivalence
# ---------------------------------------------------------------------------


class TestTextFastPath:
    def test_fast_entry_registry_and_explain(self):
        assert len(TEXT_FAST_ENTRIES) == 1
        entry = TEXT_FAST_ENTRIES[0]
        assert isinstance(entry, FastPathEntry)
        assert entry.name == "text.tokens_window_mask"
        assert entry.stage == "view"
        assert entry.modality == "text"

        pipe = Compose(
            TokenWindow(256, pad_value=0, attention_mask_target="attention_mask", source="tokens"),
            TokenMask(mask_token_id=4, mask_ratio=0.15, vocab_size=5000, pad_token_id=0, source="tokens"),
        )
        matched = match_text_fast_path(pipe)
        assert matched is not None
        assert matched[0].name == "text.tokens_window_mask"

        compiled = compile_pipeline(pipe, input_keys=["tokens"])
        assert compiled.fast_path_name == "text.tokens_window_mask"

        rep = explain(pipe, emit_warnings=False)
        assert rep.branches[0].partial_decode is True
        assert rep.branches[0].view_site == "text.tokens_window_mask"
        assert "TokenWindow" in rep.branches[0].decode_site

        # Pipelines with Python Tokenize do not match GPU fast path.
        tok_pipe = Compose(Tokenize(lambda s: [ord(c) for c in s], source="text", target="tokens"), TokenWindow(32))
        assert match_tokens_window_mask(tok_pipe) is None

    @pytest.mark.parametrize("use_compile", [False, True])
    @pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.uint16])
    def test_tokens_window_mask_mlm_exact_reference_equivalence(self, use_compile, dtype):
        rng_np = np.random.default_rng(50)
        tokens = torch.from_numpy(rng_np.integers(10, 4000, size=(8, 512), dtype=np.int64)).to(dtype=dtype)
        loss_mask = torch.from_numpy(rng_np.integers(0, 2, size=(8, 512), dtype=np.int64))
        batch = {"tokens": tokens, "loss_mask": loss_mask, "doc_id": torch.arange(8)}

        pipe = Compose(
            TokenWindow(
                128,
                pad_value={"tokens": 0, "loss_mask": 0},
                attention_mask_target="attention_mask",
                source=["tokens", "loss_mask"],
            ),
            TokenMask(
                mask_token_id=4,
                mask_ratio=0.15,
                vocab_size=4096,
                replace_probs=(0.8, 0.1, 0.1),
                ignore_index=-100,
                pad_token_id=0,
                mask_target="mask",
                source="tokens",
            ),
        )
        params = pipe.draw(np.random.default_rng(7), {"tokens": np.full((8, 1), 512, dtype=np.int64)})

        ref = _reference_compose_batch(pipe, batch, params)
        fast = tokens_window_mask(batch, pipe, params, compile=use_compile)
        compiled = compile_pipeline(pipe, input_keys=["tokens", "loss_mask"])
        via_compiled = compiled.apply_batch(batch, params, compile=use_compile)
        via_dispatch = run_text_fast_path(batch, pipe, params, compile=use_compile)

        for candidate in (fast, via_compiled, via_dispatch):
            assert torch.equal(candidate["tokens"], ref["tokens"])
            assert torch.equal(candidate["loss_mask"], ref["loss_mask"])
            assert torch.equal(candidate["attention_mask"], ref["attention_mask"])
            assert torch.equal(candidate["labels"], ref["labels"])
            assert torch.equal(candidate["mask"], ref["mask"])
            assert torch.equal(candidate["doc_id"], batch["doc_id"])

    @pytest.mark.parametrize("pad_side,truncate_side", [("right", "right"), ("left", "left")])
    @pytest.mark.parametrize("seq_len", [40, 200])
    def test_truncate_pad_and_span_mask_fast_vs_reference(self, pad_side, truncate_side, seq_len):
        rng_np = np.random.default_rng(61)
        tokens = torch.from_numpy(rng_np.integers(10, 2000, size=(6, seq_len), dtype=np.int64))
        batch = {"tokens": tokens}

        pipe = Compose(
            TruncatePad1D(
                96,
                pad_value=0,
                pad_side=pad_side,
                truncate_side=truncate_side,
                attention_mask_target="attention_mask",
                source="tokens",
            ),
            SpanMask(
                mask_token_id=3,
                mask_ratio=0.25,
                mean_span_length=4.0,
                max_span_length=12,
                vocab_size=2048,
                replace_probs=(0.8, 0.1, 0.1),
                pad_token_id=0,
                mask_target="span_mask",
                source="tokens",
            ),
        )
        params = pipe.draw(np.random.default_rng(19), {"tokens": np.full((6, 1), seq_len, dtype=np.int64)})
        ref = _reference_compose_batch(pipe, batch, params)
        fast = tokens_window_mask(batch, pipe, params, compile=False, record_params=True)

        assert torch.equal(fast["tokens"], ref["tokens"])
        assert torch.equal(fast["attention_mask"], ref["attention_mask"])
        assert torch.equal(fast["labels"], ref["labels"])
        assert torch.equal(fast["span_mask"], ref["span_mask"])
        assert "_params" in fast and len(fast["_params"]) == 6

        # Padding positions must never be masked and always carry ignore_index=-100.
        if seq_len < 96:
            assert not fast["span_mask"][~fast["attention_mask"]].any().item()
            assert torch.all(fast["labels"][~fast["attention_mask"]] == -100)

    def test_raw_batched_tensor_input(self):
        rng_np = np.random.default_rng(88)
        xs = torch.from_numpy(rng_np.integers(5, 1000, size=(4, 128), dtype=np.int64))
        pipe = Compose(
            TokenWindow(64, source="tokens"),
            TokenMask(mask_token_id=2, mask_ratio=0.2, vocab_size=1000, source="tokens"),
        )
        params = pipe.draw(np.random.default_rng(12), np.full((4, 1), 128, dtype=np.int64))
        fast_out = tokens_window_mask(xs, pipe, params)
        ref_out = torch.stack([pipe.apply(xs[i], params, i) for i in range(4)], dim=0)
        assert torch.equal(fast_out, ref_out)

    @pytest.mark.gpu
    def test_tokens_window_mask_cuda_parity(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA GPU not available")
        rng_np = np.random.default_rng(101)
        tokens_cpu = torch.from_numpy(rng_np.integers(10, 4000, size=(16, 512), dtype=np.int64))
        pipe = Compose(
            TokenWindow(256, pad_value=0, attention_mask_target="attention_mask", source="tokens"),
            SpanMask(mask_token_id=4, mask_ratio=0.15, mean_span_length=3.0, vocab_size=4096, pad_token_id=0),
        )
        params = pipe.draw(np.random.default_rng(5), {"tokens": np.full((16, 1), 512, dtype=np.int64)})
        cpu_out = tokens_window_mask({"tokens": tokens_cpu}, pipe, params)
        gpu_out = tokens_window_mask({"tokens": tokens_cpu.cuda()}, pipe, params)
        assert gpu_out["tokens"].is_cuda
        assert torch.equal(gpu_out["tokens"].cpu(), cpu_out["tokens"])
        assert torch.equal(gpu_out["labels"].cpu(), cpu_out["labels"])
        assert torch.equal(gpu_out["attention_mask"].cpu(), cpu_out["attention_mask"])
