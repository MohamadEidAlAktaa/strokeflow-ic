import string
from dataclasses import replace

import numpy as np
import pytest

from handwriting.data.augment import (
    CharacterDropoutCurriculum,
    DerenderingNoiseAugmentor,
    PairConsistentAugmentor,
)
from handwriting.data.glyphs import GLYPHS, register_glyph
from handwriting.data.synthetic import SyntheticWriterGenerator


def test_registry_coverage_and_distinct_motor_forms():
    text = string.ascii_letters + string.digits + string.punctuation
    s = SyntheticWriterGenerator().generate(text)
    assert set(s.char_ids) - {-1} == set(range(len(text)))
    assert np.isfinite(s.points).all()
    for key in "aegrsty7":
        assert 2 <= len(GLYPHS[key]) <= 3
        shapes = {tuple(stroke.tobytes() for stroke in g.strokes) for g in GLYPHS[key]}
        assert len(shapes) == len(GLYPHS[key])


def test_extensible_registry(monkeypatch):
    monkeypatch.setitem(GLYPHS, "α", [])
    register_glyph("α", "8 9 Q0 -9 1 8 Q4 14 8 0")
    sample = SyntheticWriterGenerator().generate("α α")
    assert set(sample.char_ids) == {0, 2}
    assert not len(SyntheticWriterGenerator().generate("   ").points)
    with pytest.raises(KeyError):
        SyntheticWriterGenerator().generate("☃")


def test_writer_persistence_reproducibility_and_jitter():
    writer = SyntheticWriterGenerator(123, "writer")
    first, second = [writer.generate("gesture 7") for _ in range(2)]
    replica = SyntheticWriterGenerator(123)
    assert writer.theta == replica.theta and writer.theta != SyntheticWriterGenerator(321).theta
    assert first.writer_id == second.writer_id == "writer" and first.sample_id != second.sample_id
    np.testing.assert_array_equal(first.points, replica.generate(first.text).points)
    np.testing.assert_array_equal(second.points, replica.generate(second.text).points)
    a = first.char_ids >= 0
    b = second.char_ids >= 0
    np.testing.assert_array_equal(first.char_ids[a], second.char_ids[b])
    assert first.points[0, 0] == second.points[0, 0] == 0
    assert 0.0001 < np.std(first.points[a, :2] - second.points[b, :2]) < 0.05


def test_connectors_and_whitespace_alignment():
    joined = SyntheticWriterGenerator(join_mode="full").generate("oo oo")
    plain = SyntheticWriterGenerator(join_mode="none").generate("oo oo")
    assert joined.points[:, 3].sum() == 2
    assert plain.points[:, 3].sum() == 4
    assert set(joined.char_ids) == {-1, 0, 1, 3, 4}
    assert set(plain.char_ids) == {0, 1, 3, 4}
    assert np.all(joined.points[joined.char_ids == -1, 3] == 0)


def test_affine_transform_is_shared_and_preserves_annotations():
    writer = SyntheticWriterGenerator()
    refs = [writer.generate(t) for t in ("Hello", "World")]
    target = writer.generate("again")
    backup = target.points.copy()
    new_refs, new_target = PairConsistentAugmentor(seed=62)(refs, target)
    xy = target.points[:, :2].astype(float)
    matrix = np.linalg.lstsq(xy, new_target.points[:, :2], rcond=None)[0]
    assert 0.9 <= matrix[1, 1] <= 1.1 and not np.allclose(matrix, np.eye(2))
    for before, after in zip(refs + [target], new_refs + [new_target]):
        expected = np.einsum("ij,jk->ik", before.points[:, :2], matrix)
        np.testing.assert_allclose(after.points[:, :2], expected, atol=1e-6)
        np.testing.assert_array_equal(before.points[:, 2:], after.points[:, 2:])
        np.testing.assert_array_equal(before.char_ids, after.char_ids)
    np.testing.assert_array_equal(target.points, backup)


def test_dropout_removes_all_occurrences_reindexes_and_reopens_strokes():
    writer = SyntheticWriterGenerator(join_mode="full")
    ref, target = writer.generate("bonobo"), writer.generate("o")
    timed = replace(ref, timestamps=np.arange(len(ref.points)))
    refs, unchanged = CharacterDropoutCurriculum(1.0, seed=42)(
        [timed, writer.generate("ooo"), replace(ref, char_ids=None)], target
    )
    (new,) = refs
    assert unchanged is target and ref.text == "bonobo"
    assert new.text == "bnb" and set(new.char_ids) == {0, 1, 2}
    assert new.points[:, 3].sum() == 3
    keep = np.isin(ref.char_ids, [0, 2, 4])
    np.testing.assert_array_equal(new.points[:, :2], ref.points[keep, :2])
    np.testing.assert_array_equal(new.timestamps, timed.timestamps[keep])


@pytest.mark.parametrize("fraction", [0, 0.25, 0.5, 1])
def test_dropout_fraction_includes_already_unseen(fraction):
    writer = SyntheticWriterGenerator()
    target = writer.generate("abcd")
    refs = [writer.generate(t) for t in ["abca", "ccab"]]
    output, _ = CharacterDropoutCurriculum(seed=1)(refs, target, fraction=fraction)
    unseen = set(target.text) - set("".join(s.text for s in output))
    assert len(unseen) == max(1, int(4 * fraction))


def test_reference_noise_direction_and_missed_lifts():
    writer = SyntheticWriterGenerator(join_mode="full")
    ref, target = writer.generate("ab cd"), writer.generate("test")
    before = ref.points.copy()
    noise = DerenderingNoiseAugmentor(
        p=1, jitter=0, reverse_prob=1, merge_prob=0, missed_lift_prob=1, seed=80
    )
    (changed,), unchanged = noise([ref], target)
    assert changed.points[:, 3].sum() == 1 and unchanged is target
    boundary = np.flatnonzero(ref.points[:, 3])[0] + 1
    np.testing.assert_array_equal(changed.char_ids[:boundary], ref.char_ids[:boundary][::-1])
    np.testing.assert_array_equal(changed.points[:boundary, 1], ref.points[:boundary, 1][::-1])
    np.testing.assert_array_equal(ref.points, before)
    assert DerenderingNoiseAugmentor(p=0)([ref], target)[0][0] is ref


def test_reference_noise_jitter_and_merge():
    writer = SyntheticWriterGenerator(join_mode="none")
    ref = writer.generate("oo")
    (changed,), _ = DerenderingNoiseAugmentor(p=1, merge_prob=1, reverse_prob=0, seed=42)(
        [ref], writer.generate("x")
    )
    i = np.flatnonzero(ref.points[:, 3])[0]
    assert changed.points[:, 3].sum() == 1
    assert not np.array_equal(ref.points[:i, :2], changed.points[:i, :2])
    np.testing.assert_array_equal(changed.points[i, :2], changed.points[i + 1, :2])
