# SRToolkit.analysis.style

Tests: `tests/analysis/test_style.py`

## PlotStyle

**Raises**
- ValueError: unknown font, no colours, or a width that is not positive. → `invalid_style_raises`

**Not tested, on purpose**
- The looks of PAPER and TALK (decided: judged by eye).

## PlotStyle.look

**Behaviour**
- Colour and marker follow the place in the order; colors and labels replace them. → `place_in_order_gives_the_look`
- After the last colour, they repeat with another marker. → `repeated_colour_has_another_marker`
- Approaches that are not highlighted are grey and lie below. → `highlight_greys_out_the_others`
- Names are escaped for LaTeX, labels are not. → `escaped_only_for_latex`

**Edge cases**

**Raises**
- ValueError: the approach is not in the order. → `approach_without_place_raises`

## make_style, PlotStyle.replace

**Behaviour**
- New approaches come after those in the order; the given style is unchanged. → `new_approaches_come_last`
- Takes results, runs, an analysis or names. → `approaches_of_any_source`
- Approaches whose runs are not done have a place too. → `grid_with_missing_runs`
- Any attribute can be set; the others are those of the given style. → `attributes`

**Raises**
- TypeError: another source, such as a single name. → `other_sources_raise`
- TypeError: unknown attribute. → `attributes`
- TypeError: a single name where a list is needed. → `single_name_instead_of_a_list_raises`

## PlotStyle.text

**Behaviour**
- All special characters are escaped, only for LaTeX. → `escaped_only_for_latex`

## PlotStyle.figure

**Behaviour**
- As wide as the style, with the axes row by row. → `rows_and_columns`
- Font, font size and rc hold in the block, else the user's. → `settings_inside`

**Guarantees**
- The user's settings are back after the block, also after an error. → `settings_apply_only_inside`

**Regressions**
- Ticks added after the block had the user's settings. → `ticks_keep_the_style_when_drawn_later`

## PlotStyle.legend

**Behaviour**
- Names all or the given approaches in the style's order, for a figure or axes. → `of_a_figure_or_an_axes`
- Approaches that are not highlighted share an entry. → `others_share_an_entry`
- Above a figure, it wraps to the figure's width. → `wraps_to_the_width_of_the_figure`

**Raises**
- ValueError: no approaches, or one that is not in the order. → `no_approaches_raise`

## PlotStyle.save

**Behaviour**
- Fonts are embedded as TrueType. → `fonts_are_embedded_as_truetype`
- The file is as wide as the style. → `width_is_that_in_print[standard]`

**Edge cases**
- The width stays if the user's settings crop figures. → `width_is_that_in_print[tight]`
