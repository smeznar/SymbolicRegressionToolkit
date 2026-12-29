"""Tests for SRToolkit.analysis.base, with a small analysis of its own."""

from dataclasses import dataclass

import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest

from SRToolkit.analysis import PAPER, Analysis

pytestmark = pytest.mark.filterwarnings("error:constrained_layout not applied")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@dataclass(frozen=True)
class Value:
    dataset: str | None
    approach: str
    value: float = 0.0
    noise: float = 0.0
    noise_kind: str | None = None


class Values(Analysis):
    def caption(self, dataset=None, *, noise=None, noise_kind=None):
        return f"{len(self._chosen(dataset, noise, noise_kind))} values"

    def plot(self, dataset=None, *, noise=None, noise_kind=None, ax=None, style=None, legend=None):
        chosen = self._chosen(dataset, noise, noise_kind)
        with self._drawing(chosen, ax, style, legend) as (figure, axes, style, records):
            for record in records:
                axes.plot([0], [record.value], **style.look(record.approach))
        return figure


def _drawn(figure):
    """Title and approaches of a plot."""
    [ax] = figure.axes
    return ax.get_title("left"), [line.get_label() for line in ax.lines]


def _names(legend):
    return [text.get_text() for text in legend.get_texts()]


class TestAnalysis:
    def test_sequence_of_records(self):
        """It behaves like a list of its records. (clause)"""
        records = [Value("F1", "a"), Value("F1", "b"), Value("F2", "a")]
        values = Values(records)
        assert (len(values), list(values), values[-1], values[1:]) == (3, records, records[2], records[1:])
        assert repr(values) == "Values(3 records, 2 datasets, 2 approaches)"

    def test_notebook_shows_the_figure(self):
        """A notebook gets the only plot as an image, and no figure stays open. (clause)"""
        assert Values([Value("F1", "a")])._repr_png_().startswith(b"\x89PNG")
        assert Values([])._repr_png_() is None
        assert Values([Value("F1", "a"), Value("F2", "a")])._repr_png_() is None
        assert plt.get_fignums() == []


class TestPlot:
    """What every plot gets from the base class: which records it shows, in what order and look."""

    NOISY = Values(
        [Value("F1", "a"), Value("F1", "b"), Value("F1", "a", 0, 0.1, "gaussian"), Value("F2_0123abcd", "b")]
    )
    VERSIONS = Values([Value("F2_0123abcd", "a"), Value("F2_ffff0000", "a")])

    @pytest.mark.parametrize(
        "chosen, title",
        [
            ([Value("F1", "a", 0, 0.1, "gaussian"), Value("F2", "a", 0, 0.1, "gaussian")], "gaussian noise 0.1"),
            ([Value("F1", "a"), Value("F1", "a", 0, 0.1, "gaussian")], "F1"),
            ([Value("F1", "a"), Value("F2", "a")], ""),
        ],
        ids=["noise", "dataset", "nothing"],
    )
    def test_title_is_what_the_records_share(self, chosen, title):
        """A plot of several datasets or noise levels does not name one of them. (clause)"""
        with Values(chosen)._drawing(chosen, None, None, None) as (figure, *_):
            pass
        assert _drawn(figure)[0] == title

    def test_one_dataset_and_noise(self):
        """What there is only one of can be left out; caption has the same choice. (clause)"""
        assert _drawn(self.NOISY.plot("F1", noise=0)) == ("F1", ["a", "b"])
        assert _drawn(self.NOISY.plot("F1", noise=0.1)) == ("F1, gaussian noise 0.1", ["a"])
        assert _drawn(self.NOISY.plot("F2")) == _drawn(self.NOISY.plot("F2_0123abcd")) == ("F2", ["b"])
        assert _drawn(Values([Value(None, "a")]).plot()) == ("", ["a"])
        assert self.NOISY.caption("F1", noise=0) == "2 values"

    @pytest.mark.parametrize(
        "values, choice, match",
        [
            (NOISY, {}, r"one dataset, but there are \['F1', 'F2'\]; pass dataset"),
            (NOISY, {"dataset": "F1"}, r"one noise, but there are \[0.0, 0.1\]; pass noise"),
            (NOISY, {"dataset": "F3"}, r"\[Values\] Unknown dataset \['F3'\].*F1"),
            (NOISY, {"dataset": "F2", "noise": 0.1}, "no records"),
            (VERSIONS, {"dataset": "F2"}, "'F2_0123abcd', 'F2_ffff0000'"),  # decided: never mixed
        ],
        ids=["datasets", "noise-levels", "unknown", "none", "versions"],
    )
    def test_unclear_choice_raises(self, values, choice, match):
        """The error says what to choose from. (clause, detail)"""
        with pytest.raises(ValueError, match=match):
            values.plot(**choice)

    def test_noise_kind(self):
        """Kinds of noise are not mixed; one can be chosen, for plot and caption alike. (clause)"""
        values = Values([Value("F1", "a", 0, 0.1, "gaussian"), Value("F1", "b", 0, 0.1, "laplace")])
        assert _drawn(values.plot(noise_kind="laplace")) == ("F1, laplace noise 0.1", ["b"])
        assert values.caption(noise_kind="laplace") == "1 values"
        with pytest.raises(ValueError, match="one noise_kind.*'gaussian', 'laplace'.*pass noise_kind"):
            values.plot()
        with pytest.raises(ValueError, match="Unknown noise_kind.*'gaussian', 'laplace'"):
            values.plot(noise_kind="uniform")

    @pytest.mark.parametrize(
        "noisy", [[Value("F1", "b", 0, 0.1, "gaussian")], []], ids=["with-noisy-records", "without"]
    )
    def test_noise_kind_does_not_matter_without_noise(self, noisy):
        """Records without noise pass any noise kind, as in select. (detail)"""
        values = Values([Value("F1", "a"), *noisy])
        assert _drawn(values.plot(noise=0, noise_kind="gaussian")) == ("F1", ["a"])

    def test_look_does_not_depend_on_the_choice(self):
        """An approach has the same colour in every plot of an analysis. (clause)"""
        first, other = self.NOISY.plot("F1", noise=0).axes[0], self.NOISY.plot("F2").axes[0]
        assert first.lines[1].get_color() == other.lines[0].get_color() != first.lines[0].get_color()

    def test_given_axes(self):
        """ax gets the plot, in its style, and the legend. (clause)"""
        figure, axes = plt.subplots(1, 2)
        settings = dict(mpl.rcParams)
        style = PAPER.replace(font_size=6)
        assert self.NOISY.plot("F2", ax=axes[1], style=style) is figure
        assert (len(axes[0].lines), len(axes[1].lines)) == (0, 1)
        assert axes[1].lines[0].get_linewidth() == 1
        assert (_names(axes[1].get_legend()), figure.legends) == (["b"], [])
        assert dict(mpl.rcParams) == settings

    def test_order_of_the_style(self):
        """Approaches are drawn in the style's order; the legend has only these. (clause)"""
        style = PAPER.replace(order=["z", "b"], palette=["red", "blue", "green"])
        figure = self.NOISY.plot("F1", noise=0, style=style)
        assert _drawn(figure) == ("F1", ["b", "a"])
        assert [line.get_color() for line in figure.axes[0].lines] == ["blue", "green"]  # red is that of z
        assert _names(figure.legends[0]) == ["b", "a"]


class TestPlotsInAFigure:
    """Plots inside ``with style.figure(...)``."""

    VALUES = Values([Value(f"F{i}", approach) for i in range(6) for approach in "ab"])

    def test_plots_fill_the_empty_places(self):
        """Row by row, around places that are already used. (clause)"""
        with PAPER.figure(2, 2) as (figure, axes):
            axes[1].plot([0, 1], [0, 1])
            self.VALUES.plot("F5", ax=axes[2])
            assert self.VALUES.plot("F0") is figure
            self.VALUES.plot("F1")
        assert [ax.get_title("left") for ax in axes] == ["F0", "", "F5", "F1"]
        assert self.VALUES.plot("F2") is not figure

    def test_no_place_left_raises(self):
        """More plots than places raise, and leave no figure open. (clause)"""
        with pytest.raises(ValueError, match="All 2 places"), PAPER.figure(1, 2):
            for i in range(3):
                self.VALUES.plot(f"F{i}")
        assert plt.get_fignums() == []

    def _draw(self, rows, columns, plots):
        with PAPER.replace(width=7).figure(rows, columns) as (figure, _):
            for i in range(plots):
                self.VALUES.plot(f"F{i}")
        figure.axes[-1].set_ylabel("changed afterwards")  # the layout is made again when the figure is drawn
        figure.draw_without_rendering()
        return figure, [ax.get_position() for ax in figure.axes]

    def test_last_row_is_centred(self):
        """Unused places go, and the axes are as in a full figure. (clause)"""
        figure, boxes = self._draw(3, 3, 5)
        full, expected = self._draw(2, 3, 6)
        assert len(boxes) == 5
        assert figure.get_figheight() == pytest.approx(full.get_figheight())
        assert [(box.width, box.y0) for box in boxes] == [
            pytest.approx((boxes[0].width, box.y0), abs=0.002) for box in expected[:5]
        ]
        assert boxes[3].x0 + boxes[4].x1 == pytest.approx(boxes[0].x0 + boxes[2].x1)
        assert boxes[4].x0 - boxes[3].x0 == pytest.approx(boxes[1].x0 - boxes[0].x0)
        _, [left, right, last] = self._draw(2, 2, 3)
        assert last.x0 + last.x1 == pytest.approx(left.x0 + right.x1)

    def test_single_row_takes_the_whole_width(self):
        """Unused columns go too if there is only one row. (detail)"""
        figure, boxes = self._draw(2, 3, 2)
        assert boxes[0].width > 0.35 and boxes[1].x1 > 0.95

    def test_own_drawings_keep_their_empty_axes(self):
        """Without automatic placement no axes are removed. (detail)"""
        with PAPER.figure(1, 2) as (figure, axes):
            self.VALUES.plot("F0", ax=axes[0])
        assert len(figure.axes) == 2

    def test_shared_style_and_legend(self):
        """Different analyses share the figure's style, colours and legend. (clause)"""
        style = PAPER.replace(order=["z"], palette=["black", "red", "blue", "green"])  # z is not drawn
        with style.figure(1, 2) as (figure, axes):
            Values([Value("F1", "a"), Value("F1", "b")]).plot()
            Values([Value("F1", "c"), Value("F1", "b")]).plot()
        assert [line.get_color() for ax in axes for line in ax.lines] == ["red", "blue", "blue", "green"]
        assert _names(figure.legends[0]) == ["a", "b", "c"]
        assert [ax.get_legend() for ax in axes] == [None, None]

    def test_own_style_in_a_block(self):
        """A plot's own style replaces that of the figure, so it has its own legend. (clause)"""
        with PAPER.figure(1, 2) as (figure, axes):
            self.VALUES.plot("F0", style=PAPER.replace(palette=["red", "blue"]))
            self.VALUES.plot("F1")
        colors = [[line.get_color() for line in ax.lines] for ax in axes]
        assert colors == [["red", "blue"], list(PAPER.palette[:2])]
        for legend, expected in zip((axes[0].get_legend(), *figure.legends), colors, strict=True):
            assert [line.get_color() for line in legend.get_lines()] == expected
        assert axes[1].get_legend() is None

    def test_legend_can_be_chosen(self):
        """legend works for the whole figure and for a plot. (clause)"""
        with PAPER.figure(1, 2, legend=False) as (figure, axes):
            self.VALUES.plot("F0")
            self.VALUES.plot("F1", legend=True)
        assert (figure.legends, axes[0].get_legend(), _names(axes[1].get_legend())) == ([], None, ["a", "b"])
