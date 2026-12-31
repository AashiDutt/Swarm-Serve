"""Part 1: the paper math, pinned so the prediction cannot drift silently."""

import pytest

from control import capacity as cap


def test_kv_bytes_per_token_comes_from_the_config_shape():
    assert cap.QWEN3_4B.kv_bytes_per_token == 147_456
    # Four times fewer KV heads, four times cheaper KV.
    assert cap.QWEN3_4B.kv_bytes_per_token == 4 * cap.QWEN25_3B.kv_bytes_per_token


def test_max_len_admits_fewer_than_the_app_length():
    pool = cap.kv_pool_tokens(cap.A6000, cap.QWEN3_4B)
    assert cap.kv_seqs(pool, 8192) < cap.kv_seqs(pool, 4500)


def test_a_shared_prefix_is_paid_for_once():
    # 1000 shared + n x 500 <= 10_000, so 18 fit rather than 6.
    assert cap.kv_seqs(10_000, 1_500) == 6
    assert cap.kv_seqs(10_000, 1_500, 1_000) == 18


def test_47_sequences_against_48_seats_is_not_a_prediction():
    """An early plan once called 47 "far above" 48. It is a tie."""
    assert cap.first_limiter(47, 48) == "too_close"
    assert cap.first_limiter(20, 48) == "kv"
    assert cap.first_limiter(90, 48) == "decode_slots"


def test_break_even_is_where_both_limits_meet():
    length = cap.break_even_tokens(48_000, 48)
    assert cap.kv_seqs(48_000, length) == 48
    assert cap.kv_seqs(48_000, length + 1) < 48


def test_weights_that_do_not_fit_are_refused():
    tiny = cap.Gpu("tiny", 4 * cap.GIB, 0.85, cap.GIB)
    with pytest.raises(ValueError, match="weights bind first"):
        cap.kv_pool_tokens(tiny, cap.QWEN3_4B)


def test_a_prefix_as_long_as_the_sequence_is_refused():
    with pytest.raises(ValueError):
        cap.kv_seqs(10_000, 1_000, 1_000)


def test_a_second_worker_costs_a_second_copy_of_the_weights():
    one = cap.kv_pool_tokens(cap.A6000, cap.QWEN3_4B, workers=1)
    two = cap.kv_pool_tokens(cap.A6000, cap.QWEN3_4B, workers=2)
    lost = (cap.QWEN3_4B.weight_bytes + cap.A6000.overhead_bytes) / cap.QWEN3_4B.kv_bytes_per_token
    assert one - 2 * two == pytest.approx(lost, abs=3)


def test_the_planned_load_levels_match_the_paper():
    """5, 15 and 25 agents at the 40% pool: fits, fits only with reuse, never fits."""
    pool = int(cap.kv_pool_tokens(cap.A6000, cap.QWEN3_4B, workers=2) * 0.40)
    plain, cached = 2 * cap.kv_seqs(pool, 4500), 2 * cap.kv_seqs(pool, 4500, 1500)
    assert 5 <= plain < 15 <= cached < 25


def test_kv_binds_before_32_seats_in_every_profile():
    full = cap.kv_pool_tokens(cap.A6000, cap.QWEN3_4B, workers=2)
    for fraction in (1.0, 0.40, 0.15):
        for shared in (0, 1500):
            assert cap.first_limiter(cap.kv_seqs(int(full * fraction), 4500, shared), 32) == "kv"
