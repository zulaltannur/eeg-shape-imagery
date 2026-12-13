# Stage 30: order and timing controls

Every participant received the same shape order and timing, so trial position fully determines the shape label. This stage tests how much of the decoding in the earlier stages could come from information about trial position, and adds controls for the alpha and geometry analyses.

| File | Content |
|---|---|
| `controls.py` | The analysis as it was run, step by step in one Python session: timing-only classifier, pre-stimulus windows, run decoding, leave-one-run-out, trend removal, Block 1 as a negative control (program stop times reconstructed from `experiment/sounds_exp2.psyexp` and the PsychoPy 2025.1.1 sound component, auditory responses at the expected word onsets), geometry without built-in attributes, specparam alpha analyses and the figures |
| `nested_null.py` | Permutation null in which the whole final system of stage 16, including the nested choice of feature set, is refitted for each of 100 shuffles of which trial positions carry which shape (Table 3, retrained column; Figure 3, blue markers) |
| `figure_helpers.py` | Small plotting helpers used by `controls.py` |

Run `python controls.py` from this folder with the dataset unpacked at the repository root. It writes to `results/30_order_timing_controls/` (intermediate files in its `cache/` folder) and calls `nested_null.py` at the end. The full null takes about an hour on two cores; `nested_null.py` saves its progress and can be resumed.

Additional packages: `specparam` (2.0.0rc7) for spectral parameterisation, `joblib`.

Main outputs: `part1_timing_controls.json`, `fig1_timing_controls.csv`, `nested_null.json`, `geometry_controls.json`, `alpha_spectral_parameters_per_person.csv`, `alpha_group_tests.csv`, `alpha_crossing_and_interaction.json`, `block1_sound_check.json`, `block1_program_schedule.csv`, and the revised Figures 3 (`fig3_v2_controls.png`), 7 (`fig7_v2_alpha.png`) and 9 (`fig8_v2_topography.png`).
