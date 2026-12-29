# SRToolkit.analysis.base

Tests: `tests/analysis/test_base.py`

Uses a small analysis of its own.

## Analysis, Analysis.__len__, Analysis.__getitem__, Analysis.__repr__

**Behaviour**
- Behaves like a list of its records. → `sequence_of_records`
- A notebook shows the figure if there is only one. → `notebook_shows_the_figure`

## Analysis.plot, Analysis.caption

**Behaviour**
- One dataset at one noise level, which can be left out if there is one. → `one_dataset_and_noise`
- A noise kind can be chosen. → `noise_kind`
- The title has the dataset and noise that all records share. → `title_is_what_the_records_share`
- A given axes gets the plot, in its style, and the legend. → `given_axes`
- Approaches are drawn in the style's order; the legend has only these. → `order_of_the_style`
- In a figure's block, plots fill the empty places. → `plots_fill_the_empty_places`
- Unused places go and the last row is centred. → `last_row_is_centred`
- Plots in a block share style, colours and legend. → `shared_style_and_legend`
- A plot's own style replaces that of the block, and it has its own legend. → `own_style_in_a_block`
- The legend can be chosen for the figure and a plot. → `legend_can_be_chosen`

**Guarantees**
- The user's settings are unchanged by a plot. → `given_axes`
- After the block, a plot is a figure of its own. → `plots_fill_the_empty_places`
- An approach has the same colour in every plot. → `look_does_not_depend_on_the_choice`

**Edge cases**
- Records without noise pass any noise kind. → `noise_kind_does_not_matter_without_noise`
- A single row that is not full takes the whole width. → `single_row_takes_the_whole_width`
- Without automatic placement, empty axes stay. → `own_drawings_keep_their_empty_axes`

**Raises**
- ValueError: several datasets or noise levels, or none. → `unclear_choice_raises`
- ValueError: several versions of a dataset, never mixed. → `unclear_choice_raises[versions]`
- ValueError: no place is left in the block. → `no_place_left_raises`
- ValueError: several noise kinds, or an unknown one. → `noise_kind`

**Not tested, on purpose**
- An empty place in the middle of a figure (decided: only by placing plots by hand).
