"""Tests for SRToolkit.analysis.style."""

import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest
from strategies import ScriptedApproach, make_dataset, make_grid

from SRToolkit.analysis import PAPER, PlotStyle, make_style, select, success_curve
from SRToolkit.utils.types import EvalResult, ModelResult, RunHistory


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


class TestLook:
    def test_place_in_order_gives_the_look(self):
        """Colour and marker follow the order, also if others are not drawn. (clause)"""
        style = PlotStyle(order=["a", "b", "c"], palette=["red", "blue"], colors={"b": "green"}, labels={"c": "See"})
        looks = [style.look(name) for name in "abc"]
        assert [look["color"] for look in looks] == ["red", "green", "red"]
        assert len({look["marker"] for look in looks}) == 3
        assert [look["label"] for look in looks] == ["a", "b", "See"]

    def test_repeated_colour_has_another_marker(self):
        """After the last colour, they repeat with another marker. (clause)"""
        style = PlotStyle(order=list("abcdefgh"), palette=PAPER.palette[:7])
        first, eighth = style.look("a"), style.look("h")
        assert first["color"] == eighth["color"] and first["marker"] != eighth["marker"]

    def test_highlight_greys_out_the_others(self):
        """Only highlighted approaches keep their colour, and lie on top. (clause)"""
        style = PlotStyle(
            order=["a", "b", "c"], palette=["red", "blue", "green"], colors={"a": "purple"}, highlight=["b"]
        )
        a, b, c = (style.look(name) for name in "abc")
        assert b["color"] == "blue" and a["color"] == c["color"] not in style.palette
        assert b["zorder"] > a["zorder"]

    def test_approach_without_place_raises(self):
        """Without a place in the order there is no colour. (clause)"""
        with pytest.raises(ValueError, match=r"'GP' has no colour.*make_style"):
            PAPER.look("GP")


class TestMakeStyle:
    def test_new_approaches_come_last(self):
        """Approaches in the order keep their place; the given style is unchanged. (clause)"""
        style = PlotStyle(order=["b", "a"])
        assert make_style(["c", "a", "c", "d"], style).order == ["b", "a", "c", "d"]
        assert make_style(["c", "a"], style, order=["a"]).order == ["a", "c"]
        assert style.order == ["b", "a"]

    def test_approaches_of_any_source(self):
        """Results, runs, an analysis, or names, also from an iterator. (clause)"""
        results = [
            EvalResult([ModelResult(["X_0"], 0.0)], RunHistory.from_calls([0]), name, success_threshold=0.1)
            for name in ["b", "a", "b"]
        ]
        for source in (results, iter(results), select(results), success_curve(results), iter(["b", "a"])):
            assert make_style(source).order == ["b", "a"]
        assert make_style([]).order == []

    def test_grid_with_missing_runs(self, tmp_path):
        """Approaches whose runs are not done have a place too. (clause)"""
        approaches = [ScriptedApproach(name="a"), ScriptedApproach(name="b")]
        grid = make_grid(str(tmp_path), datasets=[make_dataset(budget=3)], approaches=approaches)
        grid.jobs(approach="b")[0].run()
        assert make_style(grid).order == ["b", "a"]

    def test_other_sources_raise(self):
        """A single name is not taken for a list of letters. (detail)"""
        with pytest.raises(TypeError, match="str"):
            make_style("GP")

    def test_attributes(self):
        """Any attribute can be set; the others are those of the given style. (clause)"""
        start = PlotStyle(labels={"a": "A"}, highlight=["a"], font_size=5)
        style = make_style(["a"], start, highlight=["b"], labels={"b": "B"}, colors={"a": "red"}, width=7)
        assert style == PlotStyle(
            order=["a"], highlight=["b"], colors={"a": "red"}, labels={"b": "B"}, font_size=5, width=7
        )
        assert start.replace(width=7) == PlotStyle(labels={"a": "A"}, highlight=["a"], font_size=5, width=7)
        with pytest.raises(TypeError, match="widht"):
            make_style(["a"], widht=7)

    @pytest.mark.parametrize("name", ["order", "highlight", "palette"])
    def test_single_name_instead_of_a_list_raises(self, name):
        """It is not taken for a list of letters. (clause)"""
        with pytest.raises(TypeError, match=rf"{name}=\['red'\]"):
            make_style(["a"], **{name: "red"})


class TestText:
    def test_escaped_only_for_latex(self):
        """Special characters of names are escaped; labels are LaTeX already. (clause)"""
        name = r"# $ % & _ { } ~ ^ \ < > | a"
        latex = PlotStyle(order=["a_b", "c"], font="latex", labels={"c": r"$\alpha$"})
        assert PAPER.text(name) == name
        assert latex.text(name) == (
            r"\# \$ \% \& \_ \{ \} \textasciitilde{} \textasciicircum{} \textbackslash{} \textless{} \textgreater{} \textbar{} a"
        )
        assert [latex.look(approach)["label"] for approach in ("a_b", "c")] == [r"a\_b", r"$\alpha$"]


class TestFigure:
    @pytest.mark.parametrize(
        "attributes, setting, value",
        [
            ({"font_size": 5}, "font.size", 5),
            ({"font_size": None}, "font.size", 13),
            ({"font_size": 5, "rc": {"font.size": 9}}, "font.size", 9),
            ({"font": "serif"}, "font.family", ["STIXGeneral"]),  # the font like Times that matplotlib has
            ({"font": "latex"}, "text.usetex", True),
        ],
        ids=["size", "size-of-the-user", "rc", "serif", "latex"],
    )
    def test_settings_inside(self, attributes, setting, value):
        """The style's settings hold in the block, else those of the user. (clause)"""
        # The error leaves the block before anything is drawn, so LaTeX need not be installed.
        with mpl.rc_context({"font.size": 13}), pytest.raises(RuntimeError), PlotStyle(**attributes).figure():
            assert mpl.rcParams[setting] == value
            raise RuntimeError

    def test_settings_apply_only_inside(self):
        """The user's settings are back after the block, also after an error. (clause)"""
        before = dict(mpl.rcParams)
        with pytest.raises(RuntimeError), PlotStyle(font_size=5, rc={"axes.grid": False}).figure():
            raise RuntimeError
        assert dict(mpl.rcParams) == before

    def test_rows_and_columns(self):
        """The figure is as wide as the style, with the axes row by row. (clause)"""
        with PAPER.figure(rows=2, columns=3) as (figure, axes):
            assert (figure.get_figwidth(), len(axes)) == (PAPER.width, 6)
            place = axes[4].get_subplotspec()
            assert (place.rowspan.start, place.colspan.start) == (1, 1)

    def test_ticks_keep_the_style_when_drawn_later(self, tmp_path):
        """Ticks that matplotlib adds after the block look like the others. (regression)"""
        with PAPER.replace(font_size=5).figure() as (figure, [ax]):
            ax.plot([0, 1], [0, 1])
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 5))
        figure.savefig(tmp_path / "x.png")
        assert len({label.get_fontsize() for label in ax.get_xticklabels()}) == 1


class TestLegend:
    STYLE = PlotStyle(order=["a", "b", "c"])

    @staticmethod
    def _names(legend):
        return [text.get_text() for text in legend.get_texts()]

    def test_of_a_figure_or_an_axes(self):
        """All approaches or the given ones, in the style's order. (clause)"""
        with self.STYLE.figure() as (figure, [ax]):
            self.STYLE.legend(figure)
        self.STYLE.legend(ax, ["c", "a"])  # after the block, where the settings are the user's
        assert self._names(figure.legends[0]) == ["a", "b", "c"]
        assert self._names(ax.get_legend()) == ["a", "c"]
        assert ax.get_legend().get_texts()[0].get_fontsize() == 8

    def test_others_share_an_entry(self):
        """Approaches that are not highlighted are one entry. (clause)"""
        style = self.STYLE.replace(highlight=["b"])
        with style.figure() as (figure, _):
            style.legend(figure)
            style.legend(figure, ["b"])
        assert [self._names(legend) for legend in figure.legends] == [["b", "others"], ["b"]]
        others = figure.legends[0].get_lines()[1]
        assert others.get_color() == style.look("a")["color"]

    @pytest.mark.parametrize("length, rows", [(1, 1), (15, 3), (30, 6)], ids=["short", "long", "one-per-row"])
    def test_wraps_to_the_width_of_the_figure(self, length, rows):
        """It lies above the plots and has more rows for long names. (implied)"""
        style = PlotStyle(order=[letter * length for letter in "abcdef"])
        with style.figure() as (figure, [ax]):
            style.legend(figure)
        [legend] = figure.legends
        box = legend.get_window_extent()
        assert box.x0 >= 0 and box.x1 <= figure.bbox.width and box.y0 >= ax.bbox.y1
        assert len({round(text.get_window_extent().y0) for text in legend.get_texts()}) == rows

    @pytest.mark.parametrize(
        "style, approaches, match",
        [(PAPER, None, "no approaches"), (STYLE, ["d"], "'d'")],
        ids=["none", "not-in-order"],
    )
    def test_no_approaches_raise(self, style, approaches, match):
        """There must be approaches to name, with a place in the order. (clause)"""
        with style.figure() as (figure, _), pytest.raises(ValueError, match=match):
            style.legend(figure, approaches)


class TestSave:
    def test_fonts_are_embedded_as_truetype(self, tmp_path):
        """Fonts are embedded, and not as Type 3, which some venues reject. (clause)"""
        with PAPER.figure() as (figure, [ax]):
            ax.set_title("A title")
        PAPER.save(figure, tmp_path / "figure.pdf")
        content = (tmp_path / "figure.pdf").read_bytes()
        assert b"/FontFile2" in content and b"/Type3" not in content

    @pytest.mark.parametrize("bbox", ["standard", "tight"])
    def test_width_is_that_in_print(self, bbox, tmp_path):
        """The file is as wide as the style, also if the user crops figures. (clause, detail)"""
        with mpl.rc_context({"savefig.bbox": bbox}):
            with PAPER.figure() as (figure, [ax]):
                ax.set_title("A title")
            PAPER.save(figure, tmp_path / "figure.pdf")
        [width] = re.findall(rb"/MediaBox \[ ?0 0 ([\d.]+)", (tmp_path / "figure.pdf").read_bytes())
        assert float(width) == pytest.approx(3.4 * 72)  # points


@pytest.mark.parametrize(
    "arguments, match",
    [({"font": "comic"}, "Unknown font 'comic'"), ({"palette": []}, "no colours"), ({"width": 0}, "positive")],
    ids=["font", "palette", "width"],
)
def test_invalid_style_raises(arguments, match):
    """Values that cannot be drawn raise at once. (clause)"""
    with pytest.raises(ValueError, match=match):
        PlotStyle(**arguments)
