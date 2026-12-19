"""Properties of score-ranked hit merging across videos and time windows."""

import pytest

from vidsearch.core import merge_hits

hypothesis = pytest.importorskip("hypothesis")
st = pytest.importorskip("hypothesis.strategies")

# Small domains deliberately produce score ties and repeated timestamps.
scores = st.sampled_from([0.25, 0.5, 0.75, 1.0])
timestamps = st.integers(0, 40).map(lambda t: t / 2)
hits = st.tuples(scores, st.fixed_dictionaries({"video": st.sampled_from(["a", "b", "c"]), "t": timestamps}))


@hypothesis.given(st.lists(hits, max_size=40), st.sampled_from([0.0, 0.5, 1.0, 3.0, 10.0]))
def test_merged_hits_are_separated_and_account_for_every_input(original, window):
    merged = merge_hits(original, window=window)
    assert len(merged) <= len(original)
    for i, hit in enumerate(merged):
        assert hit in original
        _, meta = hit
        for _, other in merged[:i]:
            if meta["video"] == other["video"]:
                assert abs(meta["t"] - other["t"]) > window

    for score, meta in original:
        assert any(
            kept_score >= score and kept["video"] == meta["video"] and abs(kept["t"] - meta["t"]) <= window
            for kept_score, kept in merged
        )


@hypothesis.given(st.lists(hits, max_size=40, unique_by=lambda hit: (hit[1]["video"], hit[1]["t"])))
def test_zero_window_preserves_ranked_hits_with_distinct_video_timestamps(original):
    ranked = sorted(original, key=lambda hit: hit[0], reverse=True)
    assert merge_hits(ranked, window=0) == ranked


@hypothesis.given(scores, st.lists(timestamps, min_size=2, max_size=20, unique=True))
def test_equal_scores_keep_the_first_hit_in_an_overlapping_group(score, times):
    tied = [(score, {"video": "a", "t": t}) for t in times]
    assert merge_hits(tied, window=max(times) - min(times)) == [tied[0]]
