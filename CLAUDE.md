# CLAUDE.md

## Project
GFM (Global Flood Model): tile-based global coastal flood hazard pipeline extending
Deltares' Aqueduct Coastal Flooding method. Per DeltaDTM tile it prepares DEM/mask/
friction/water-level boundaries, runs a Python fast-marching eikonal flood solver per
(tile, return period, SLR scenario), merges to spatial chunks, then runs exposure/
adaptation analysis and benchmark validation. A separate SFINCS sub-pipeline
(`sfincs_tiles/`) calibrates/validates the eikonal solver against SFINCS on the HPC.

## Layout & entry points
- `preparation/run_preparation.py`: run first; builds tile grid + boundary inputs.
- `Snakefile`: targets `preprocess`, `simulate`, `postprocess`, `all`.
  Rules in `snakemake_workflow/rules/`, rule scripts in `snakemake_workflow/scripts/`.
- HPC/SLURM: `hpc/gfm_hpc.py` is the front door (config views, job generation, submission,
  progress); it drives `snakemake_workflow/scripts/generate_hpc_*.py` (see `docs/hpc.md`).
  `hpc/harness.py` runs the plans in `hpc/plans/` under one core budget: steps marked
  `destructive` run only with `--allow-destructive`, a `gate:` step waits for `mark-done`.
- `analysis/run_analysis.py`: exposure/adaptation figures (HPC exposure jobs also
  import `analysis/compute_exposure_analysis.py`).
- `case_studies/` (Bangkok/Chao Phraya, global deltas: run after their scenario's pipeline) and
  `studies/` (research outside the pipeline; data under `<data_root>/investigations/<topic>/`).
- `validation/run_validation.py`: eikonal vs national hazard maps (soft-scored HR/FAR/CSI) and SF Bay
  CoSMoS, then the `validation.diagnostics` cause analyses; figures copied to `<figures_root>/<run>/validation/`.
  Scope is ONLY Scotland, Wales, England, New Brunswick and California/SF Bay (+ subregions);
  SF Bay and England FZ2/FZ3 run via standalone scripts in `validation/`. Do not add
  other countries back without asking.
- `sfincs_tiles/generate_calibration_jobs.py run` (via `hpc/gfm_hpc.py sfincs`):
  eikonal vs SFINCS calibration on every hop-0 tile, HPC only. `run_final_tile.sh` is the per-tile worker;
  `tile_steps.py` stamps each step's inputs and settings, and a step reruns when they change.
- `src/`: shared library, flat layout; scripts add it via `sys.path.insert`. Follow the
  sibling file's pattern; do not introduce packaging/relative imports.

## Config
- `snakemake_workflow/config/config.yml` is the single source of truth for every pipeline.
- Machine-specific paths go in `config_local.yml` (gitignored, auto-loaded). Never put
  per-machine values in `config.yml`.
- HPC site values: gitignored `config_hpc.yml` (copy `config_hpc.example.yml`); the HPC
  generators, harness plans and SFINCS jobs require it. Never put site values in `config.yml`.
- Output locations derive from `paths.root` and `paths.run` (`{run_root}`, `{investigations_root}`,
  `{variant}` placeholders); a scenario override sets its own `paths.run` and `tile_grid.path`.
- `*_materialized.yml` are generated; never hand-edit them.

## Environments
- `gfm` (environment.yml): main pipeline, analysis, validation, and all plotting
  (including sfincs_tiles plot scripts). Snakemake pinned to 7.32.4.
- `hydromt-sfincs-dev` (environment_sfincs.yml): sfincs_tiles model build/run only.
  Its matplotlib is broken; never plot in it.
- Env names and interpreter paths on this machine: see CLAUDE.local.md.

## Commands
- Dry run: never on the full DAG (it is split into parallel HPC jobs; a full local `-n all`
  does not finish). Use the subset config instead, via
  `GFM_CONFIG_PATH=snakemake_workflow/config/bangkok_chao_phraya_materialized.yml`
  `snakemake -n all --forceall --cores 1` (~10 s). It needs the Bangkok subset
  `processed_inputs/tiling/subsets/bangkok_chao_phraya.gpkg` on `<data_root>`
  (`hpc/plans/case_studies_rerun.yml` builds it). Baseline job count: see CLAUDE.local.md.
- `profiles/default/config.yaml` (auto-loaded) sets `rerun-triggers: [mtime, params, input, software-env]`:
  code/comment edits never re-run outputs. A real logic change needs its outputs removed or re-run explicitly.
- Local run: `snakemake all --cores 4 --resources mem_mb=8000`
- Tests: `pytest` in `gfm` runs the default suite (~1 min; `slow` and `needs_data` excluded,
  sfincs_* skipped); `pytest -m slow`, `pytest -m needs_data` run those. A default-run test
  over 30 s fails (`GFM_SLOW_TEST_S` overrides). In `hydromt-sfincs-dev`: `pytest tests/sfincs_*`.
- Lint: `ruff check .` must stay clean.
- Progress monitors (`hpc/monitor/check_*_progress.py`, `sfincs_tiles/check_calibration_progress.py`):
  the user runs these themselves, usually on the HPC. Give the command, don't run it.

## Data
Inputs/outputs live under `<data_root>` (= `paths.root`; this machine's mounts: CLAUDE.local.md);
layout in `docs/layout.md`. Never write to, move, or delete anything under
`<data_root>` or the model output directories; moves and deletions there are harness plan steps
the user runs. The repo holds code only: study data and figures live under `<data_root>`
(`investigations/<topic>/`, `figures/`).

## References
- A question about how a specific study, paper or model did something (method, data, parameter,
  equation) is answered from `<data_root>/references/` first, before memory or the web. File names
  are mostly publisher IDs: identify a paper by its first page, then read the section that answers
  the question. Cite the file and page; if the study is not there, say so before using another source.

## Do not touch without asking
- Output path patterns and wildcard constraints in `snakemake_workflow/rules/*.smk`:
  changing them orphans existing outputs under `<data_root>`.
- `snakemake_workflow/config/config.yml` defaults, `data_catalog_*.yml`.
- Pinned versions in `environment.yml` / `environment_sfincs.yml`.
- `sfincs_tiles/` while an HPC batch is running (ask whether one is).

## Conventions
- The per-tile solve lives in `src/eikonal_runner`: `TileScenarioRunner` (one process per tile,
  all its scenarios) and `run_tile_scenario` (one scenario); `run_eikonal.py` (Snakemake) and
  `run_eikonal_cli.py` (HPC) are thin wrappers - change behaviour there, not in them.
- Docstrings and comments follow the documentation standard below.
- Stale code and one-off diagnostics are deleted (git history keeps them), not archived.
- Open questions, deferred decisions and work still to tackle go to `TODO.md` by default,
  not only into chat. A closed study keeps its outcome and numbers in `docs/findings/<topic>.md`
  (naming the last commit with its code) and its data in `<data_root>/investigations/<topic>/`.

## Verification
- Docs/comments only: ruff; token stream (minus comments and docstrings) and docstring-stripped
  AST equal to `git show HEAD:<file>`.
- Moves/splits: every moved definition AST-identical to HEAD and defined once.
- Behaviour parity: old code in a `git worktree` and new code on the same inputs (synthetic, or
  real tiles read from `<data_root>` with outputs to `.cleanup_baseline/`); compare raster hashes,
  GeoPackage geometry/attribute hashes and CSV/DataFrame equality.
- Config edits: `materialize_configs.py --out-dir <scratch>` before and after; compare parsed values.
- Rules: Bangkok `--forceall` dry-run job count against the baseline (CLAUDE.local.md).
- Harness plans: the tests load every plan and `bash -n` every step; run a plan's destructive
  steps on a mock tree in scratch before the user runs it.

## Figures

General rules: §9 of the general CLAUDE.md. Project specifics:

- Style module: `src/figure_style` (style, sizes, fonts, project colour
  assignments, save helper).
- No titles or subtitles; annotations kept to a minimum (axis labels, colour
  bars).
- Every panel is numbered (a), (b), ... just outside its top-left corner
  (`panel_letters`). No separate per-panel titles: a small-multiple's short
  row/column header (e.g. "SSP2-4.5", "2100") is appended to the letter as
  one left-aligned string - "(a) SSP2-4.5" via
  `panel_letters(ax, letter, label=...)` - not a centered `ax.set_title`
  floating independently of the letter it has to line up with. No line
  breaks in `label`: a second line sits under the letter, not after it.
- Every figure gets a description `<figure>.txt` next to it: the main message
  in one sentence, then what is shown and what each colour, line style and
  marker means, plus CRS and uncertainty definition where relevant (`write_caption`).
- Maps always show land in light grey for orientation (`add_land`).
- Figure widths: 180 mm.

## Documentation standard

Documentation is for future readers of the code, not a record of this session.

- Never write change history into code or docs: no "previously", "updated to",
  "now handles", "refactored", "fixed", phase/step references, or dates.
  Git is the changelog. If a summary of changes is needed, put it in the
  commit message or say it in chat.
- Docstrings: one summary line in the imperative, max ~80 chars. Add further
  lines ONLY for things not inferable from the signature: units, datums and
  sign conventions, assumptions, valid ranges, the equation or paper the
  function implements, non-obvious side effects or failure modes.
- No Parameters/Returns sections that only repeat the type hints. Document a
  parameter only when its name and type do not make it obvious.
- No docstrings on private helpers, trivial wrappers, dunder methods, or tests
  unless a non-obvious assumption is involved.
- Inline comments explain WHY, never WHAT. Delete comments that paraphrase the
  code. Keep comments that encode a physical/numerical assumption or a
  reference.
- Module docstring: one or two lines on purpose and main entry point. No file
  listings, no author/date headers.
- README per package: purpose, how to run, key config options. Target under
  40 lines. Top-level README: under 120 lines. No feature lists, no "overview"
  prose that repeats the directory names.
- Do not create new .md files (NOTES, SUMMARY, CHANGES, DESIGN, etc.) unless
  asked. Report in chat instead.
- Prefer self-explanatory names over comments. If a comment is needed to
  explain a name, rename.
- When unsure whether to document something: leave it out. Missing docs are
  cheap to add; noise is expensive to remove.
