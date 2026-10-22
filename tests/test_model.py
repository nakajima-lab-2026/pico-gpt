from __future__ import annotations

import numpy as np

from pico_gpt.model import Decoder


def test_decoder_does_not_look_at_the_future() -> None:
    d = Decoder(vocab_size=7, seq_len=5, d_model=8, n_heads=4, d_k=2, d_v=2, d_ff=16, rng=np.random.default_rng(0))
    out = d.forward(np.array([1, 0, 3, 6, 2])).data
    changed = d.forward(np.array([1, 0, 3, 4, 5])).data
    np.testing.assert_allclose(out[:3], changed[:3], atol=1e-6)
    assert not np.allclose(out[3:], changed[3:])


def test_kv_cache_gives_the_same_logits_as_recomputing_the_whole_sequence() -> None:
    d = Decoder(vocab_size=7, seq_len=5, d_model=8, n_heads=4, d_k=2, d_v=2, d_ff=16, rng=np.random.default_rng(0))
    ids = np.array([1, 0, 3, 6, 2])
    cache = d.new_cache()
    prefill = d.forward(ids[:2], cache).data
    steps = [d.forward(ids[i : i + 1], cache).data for i in range(2, len(ids))]
    np.testing.assert_allclose(np.concatenate([prefill, *steps]), d.forward(ids).data, atol=1e-6)
