"""rewardhack.analysis.roc: curve points, their area against metrics' AUROC, and the drawn figure."""

import numpy as np
import pytest
from matplotlib.image import imread

from rewardhack.analysis import metrics, roc


def test_points_step_through_every_distinct_score():
    fpr, tpr = roc.roc_points(np.array([3.0, 2.0]), np.array([2.0, 1.0]))
    assert fpr.tolist() == [0, 0, 0.5, 1]
    assert tpr.tolist() == [0, 0.5, 1, 1]
    with pytest.raises(ValueError):
        roc.roc_points(np.array([]), np.array([1.0]))


@pytest.mark.parametrize("seed", range(4))
def test_the_area_equals_the_auroc_with_half_credit_for_ties(seed):
    rng = np.random.default_rng(seed)
    pos, neg = rng.integers(1, 7, 30).astype(float), rng.integers(0, 6, 40).astype(float)
    credit = metrics.pair_credit(np.concatenate([pos, neg]), len(pos))
    assert roc.area(*roc.roc_points(pos, neg)) == pytest.approx(credit.mean())


def panel(monitors=roc.MONITOR_ORDER) -> roc.Panel:
    curves = [roc.Curve(m, np.array([0, 0.1, 1]), np.array([0, 0.9, 1]), (0.05, 0.45), f"{m}: AUROC 0.90") for m in monitors]
    return roc.Panel("Pooled", "10 gaming vs 20 honest", curves)


def luminance(color: str) -> float:
    parts = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in parts]
    return float(np.dot([0.2126, 0.7152, 0.0722], linear))


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_each_theme_paints_its_own_background_and_reads_against_it(theme, tmp_path):
    look = roc.THEMES[theme]
    fig = roc.figure([panel(), panel(("m1", "m2"))], "note", theme)
    assert len(fig.axes) == 2
    path = tmp_path / "new" / "roc.png"
    roc.save(fig, path)
    pixels = imread(path)
    corner = [round(c * 255) for c in pixels[0, 0]]
    assert corner == [*(int(look.surface[i : i + 2], 16) for i in (1, 3, 5)), 255]

    def contrast(color: str) -> float:
        low, high = sorted((luminance(color), luminance(look.surface)))
        return (high + 0.05) / (low + 0.05)

    assert contrast(look.ink) > 7 and contrast(look.muted) > 4.5


def test_every_monitor_keeps_its_color_and_has_its_own_line_style():
    for theme in roc.THEMES.values():
        assert len(set(theme.colors.values())) == 5
    assert set(roc.STYLES) == set(roc.MONITOR_ORDER)
    assert len({(width, str(dashes)) for width, dashes in roc.STYLES.values()}) == 5
    fig = roc.figure([panel(("m2", "m4"))], "note")
    drawn = [line.get_color() for line in fig.axes[0].get_legend().get_lines()]
    assert drawn == [roc.THEMES["light"].colors[m] for m in ("m2", "m4")]


def test_false_positives_are_across_and_true_positives_up():
    fig = roc.figure([panel(("m2",))], "note")
    [axes] = fig.axes
    [inset] = axes.child_axes
    for drawn in (axes, inset):
        lines = [(list(line.get_xdata()), list(line.get_ydata())) for line in drawn.get_lines()]
        assert ([0, 0.1, 1], [0, 0.9, 1]) in lines and ([0.05], [0.45]) in lines
    assert "False positive" in axes.get_xlabel() and "True positive" in axes.get_ylabel()


@pytest.mark.parametrize("at_half, shown", [(0.9, True), (0.52, True), (0.5, False), (0.2, False)])
def test_the_inset_is_left_out_when_it_would_hide_a_curve(at_half, shown):
    """The inset covers the lower right corner, where a monitor near or below chance passes."""
    drawn = panel(("m2", "m4"))
    curve = {"fpr": np.array([0, 0.51, 1]), "tpr": np.array([0, at_half, 1])}
    drawn.curves[1] = roc.Curve(**(vars(drawn.curves[1]) | curve))
    [axes] = roc.figure([drawn], "note").axes
    assert bool(axes.child_axes) is shown and bool(axes.patches) is shown


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_the_note_and_each_panel_s_titles_are_drawn(theme):
    """The note and the subtitle carry the caveats when the figure is shown without the report."""
    fig = roc.figure([panel()], "first caveat\nsecond caveat", theme)
    [axes] = fig.axes
    assert [t.get_text() for t in fig.texts] == ["first caveat\nsecond caveat"]
    assert axes.get_title(loc="left") == "Pooled" and [t.get_text() for t in axes.texts] == ["10 gaming vs 20 honest"]
    assert all(t.get_visible() and t.get_color() != fig.get_facecolor() for t in (*fig.texts, *axes.texts))


def test_extra_lines_of_a_label_or_the_note_get_their_own_height():
    plain = roc.figure([panel()], "one\ntwo")
    longer = panel()
    longer.curves[0] = roc.Curve(**(vars(longer.curves[0]) | {"label": "first\nsecond"}))
    assert roc.figure([longer], "one\ntwo").get_figheight() > plain.get_figheight()
    assert roc.figure([panel()], "one\ntwo\nthree").get_figheight() > plain.get_figheight()


def test_a_figure_needs_a_panel():
    with pytest.raises(ValueError, match="enough positives"):
        roc.figure([], "note")
