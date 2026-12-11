# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

### Fixed

- Compile equalities between indexed Boolean decision variables with the HiGHS backend.
- Match the Find and Replace dialog colors to the IDE theme.
- Warn when solving an empty or whitespace-only model instead of attempting to compile it.
- Close local GenAI pricing files after reading to avoid unclosed-file warnings.

### Changed

- Count isolated Tk tests in IDE coverage and exercise editor, dialog, and solver workflows with real widgets.

### Removed

## [v2.11.1] - 2026-12-09

### Added

### Fixed

- Keep the IDE responsive during Python, LP, and MPS exports by compiling in a cancellable background process regardless of editor size.
- Limit the current data sent by Save Exemplar to 32 KiB and omit IDE session context while still saving the full data locally.

### Changed

- Center the Generate and Ask selectors between the top of the Rhetor sidebar and the prompt, which aligns with the inner Model and Data text boxes.
- Match active Generate/Ask and Compare Model selector colors to the session-list selection color.

### Removed

## [v2.11.0] - 2026-12-09

### Added

- Browse and retrieve MIPLIB-PyOPL models under Remote exemplars in the Retrieve Exemplar dialog.

### Fixed

- Show the selected few-shot exemplar filenames in GenAI output, not just the candidate count.
- Skip retrieved exemplars with data files over 32 KiB in Rhetor GenAI and the standalone Copilot generation skill, using the next ranked matches instead.
- Match the Review Changes dialog surfaces to the IDE theme, removing white blocks while preserving diff highlights.
- Keep the first row visible when opening Retrieve Exemplar and use more compact folder indentation.

### Changed

- Start exemplar folders collapsed and enlarge the download status text in Retrieve Exemplar.
- Browse packaged and local models in expandable folders in Retrieve Exemplar.

### Removed

## [v2.10.0] - 2026-11-27

### Added

- Highlight the editor line containing the caret unless text is selected.
- Highlight the active editor line number in the gutter.
- Return HiGHS IIS constraints with PyOPL labels and variable bounds for infeasible models.

### Fixed

- Prevent placeholder hints in text inputs from being selected.
- Match the Attach output checkbox background and text color to the active sidebar theme.

### Changed

- Align the PyOPL Modeller agent and generation skill with GraphChain's shared "literate style" commenting guidance, removing additional prose-style prescriptions.
- Raise the editor live syntax validation and highlighting limit from 10,000 to 100,000 characters.
- Reduce the size of the GenAI attachment paperclip icon.
- Use a consistent theme background throughout the Compare Models dialog.
- Replace the Compare Models empty label frames with continuous one-pixel panel borders.
- Restore inset padding for output text and session-list items while keeping thin borders on their surrounding panels.

### Removed

## [v2.9.2] - 2026-11-20

### Added

### Fixed

- Stop a solver worker still flushing queued logs after its result is received so the IDE can quit after a Gurobi solve.
- Avoid repeated copying of the HiGHS solution vector when collecting variable values after a solve.
- Avoid quadratic Gurobi model construction for equality-filtered variable lookups in imported LP/MPS models.
- Speed up HiGHS compilation of imported models by reusing static iterator domains and avoiding variable scans for indexed parameters.
- Respect changing indexed-set and range domains and shadowed iterators when evaluating HiGHS equality filters.
- Preserve the objective sense when imported HiGHS models contain a parameter named `sense`.

### Changed

- Show the IDE themes as Light and Dark in the Settings menu.
- Refine the IDE dark palette with an inset tab strip, darker output panel, and blue text selections.
- Use a lighter dark-theme editor foreground for untagged text, including comments.
- Apply the dark palette to Compare Models and Retrieve/Save Exemplar dialogs.
- Raise the LB/UB chart legend to leave more room above the plotted lines.

### Removed

## [v2.9.2] - 2026-11-20

### Added

- Import a single dropped LP/MPS file from the editor or its tab bar; reject mixed or multiple import drops explicitly.
- Add a CLI LP/MPS import command with progress reporting and Ctrl-C cancellation.

### Fixed

- Clear large data tab dirty markers after the editor returns to the saved contents.
- Keep imported and opened data tabs clean until edited, including large files.
- Keep large model/data saves and Python/LP/MPS exports responsive with cancellable progress; preserve existing destinations until output is complete.
- Restore editor dirty-tab updates and solver cleanup when closing the IDE.
- Preserve Gurobi and HiGHS incumbents on IDE Stop by prioritizing final results over solver logs and waiting asynchronously for graceful interruption; a second Stop forces termination.
- Avoid sending one live-log message per solution variable before delivering the final solver result.
- Keep the IDE responsive when starting solves with unchanged large data files by reusing their on-disk contents and deferring validation to the solver process; avoid duplicating large data in session snapshots.
- Keep CLI solves interruptible during large data compilation and avoid eager serialization of solver input in logs.
- Avoid dense constraint-matrix snapshots when generating HiGHS solve code; retain the existing dense `LinearProblem` export representation for now.
- Show non-blocking progress when opening large data files from the file menu, drag-and-drop, exemplars, or saved sessions.
- Expand the editor gutter as needed so large row numbers are not clipped.
- Keep the IDE responsive during native HiGHS import and open large generated data files in scheduled chunks.
- Match the model import progress dialog's background, spacing, and controls to the active IDE theme.
- Run the isolated IDE text-padding test reliably during unittest discovery.
- Declare the MIT license with SPDX metadata and include the license file in builds.

### Changed

- Separate import data-vector writing and share solver input-file checks to clear Lizard complexity warnings without changing solver behavior.
- Stream OPL data tokens through SLY, use constant-time integer range indexing without losing non-integer index compatibility, and avoid formatting unused HiGHS debug messages during parameter lookup.
- Show a CLI progress bar during model import without adding a dependency; native HiGHS file reading remains indeterminate.

### Removed

## [v2.9.0] - 2026-11-19

### Added

- Show import progress in a responsive dialog with a Stop button for LP/MPS conversion.
- Import LP and MPS models through the File menu into timestamped OPL model/data files in `tmp/` using HiGHS.
- Accept a root folder as input to batch solving, including nested model folders and reports beside the folder.
- Place Export Model in its own File menu section after the save actions.

### Fixed

- Use ttkbootstrap's standard notebook tabs, including its tab borders and selected state.
- Match Retrieve Exemplar list and description surfaces to the active IDE theme, with consistent thin borders on the list and search field.
- Remove redundant section captions from Compare Models and use a thin, theme-matched results border.
- Remove gray fills and borders from the solver progress chart while retaining visible theme-colored axes.
- Add breathing room between the GenAI output checkbox and its label.
- Keep the scrollable widget's thin border visible beside its overlay scrollbar.
- Avoid scrollbar thumb jitter by keeping the overlay placed during scrolling.
- Style ttkbootstrap's orientation-specific scrollbars and defer their first display until the thumb range is applied.
- Keep scrollbar thumb centers and end caps uniformly colored using the theme's standard styling.
- Blend the light-theme scrollbar trough into the editor surface so only its thumb is visible.
- Restore internal padding in multiline text boxes throughout Rhetor.
- Add matching internal spacing to lists while keeping their borders thin.
- Keep the live solver output border and colors consistent with the final output box.
- Use maintained ttkbootstrap themes and align dark surfaces across the main window and dialogs.
- Keep GUI startup responsive with large saved data files by skipping expensive fold scanning while still restoring their editor contents.
- Keep large LP/MPS imports responsive by reading HiGHS matrix and column vectors once and wrapping generated data lines for the editor.
- Stop CLI batch solving gracefully on Ctrl-C after the active instance, preserving resumable reports and exit status 130.
- Open the GenAI attachment picker only once per double-click, including when file selection is cancelled.

### Changed

- Require Python 3.11+ and raise vulnerable dependency minimums for Pillow, MCP, and Black; upgrade ttkbootstrap to support patched Pillow.
- Update the Rhetor SKILL.md guide section to document the PyOPL Modeller agent profile and its separate generation and review skills.

### Removed

## [v2.8.2] - 2026-11-18

### Added

### Fixed

- Drain the solver result queue before joining or force-stopping its worker so large interrupted solutions are not lost.
- Return solver statistics and the best incumbent on IDE Stop for HiGHS and Gurobi, falling back to a forced stop if the solver does not respond.
- Report the number of improving HiGHS MIP solutions in the live solve progress window and final summary.

### Changed

- Float scrollbars over scrollable content throughout the IDE and its dialogs, showing them only while scrolling.
- Show "Exemplar name" as a muted, unselected placeholder inside the Save Exemplar field instead of a label above it.
- Replace the GenAI attachment count label with a paperclip icon centered over the empty attachment list.
- Show the GenAI prompt guidance as muted placeholder text inside the empty composer instead of a label above it, keeping the caret before the hint when clicked.
- Show "Search exemplars" as muted placeholder text inside the exemplar search field instead of a label above it.
- Move the PyOPL modeling guidance from repository-wide Copilot instructions into the PyOPL Modeller agent profile.

### Removed

## [v2.8.0] - 2026-11-18

### Added

- Show Interrupt in the main GenAI button while generating an exemplar description; cancelling discards the pending result without blocking the UI.
- Mark model and data tabs with a bullet when their editor has unsaved changes.
- Add unittest coverage for GenAI exemplar distillation and ranking-worker paths.
- Add focused coverage for projected observable mappings, indexed expressions,
  parameter contracts, grounding, and input validation.
- Add tests for index safety, parser errors, solver code generation, and HiGHS export.
- Expand coverage for tuple and parameter validation, filtered constraints,
  solver bounds, Boolean code generation, and linear-expression handling.
- Expand PyOPL and Rhetor MCP coverage for tool routing, mapping dispatch,
  solver settings, provider fallbacks, and error handling.
- Expand CLI coverage for input validation, mapping comparisons, solver errors,
  GenAI failures, and IDE dispatch.
- Add core compiler tests for boolean simplification, implication rewriting,
  min/max lowering, and ground conditional evaluation.
- Expand unittest coverage for shared GenAI helpers and generative solve flows.
- Expand GraphChain coverage for retries, node failures, recovery, and async execution.

### Fixed

- Allow syntax highlighting in the read-only exemplar review previews without treating them as the main model/data editors.
- Open the exemplar name dialog after the macOS File menu action returns, avoiding a modal wait inside menu tracking; focus its field after it is visible.
- Preserve trailing newlines on model/data Save As and regular Data Save; keep the previous file path and clean baseline if saving fails.
- Protect editor replacements (new model/session, file open/drop, exemplar and session restore, revision apply, and MCP writes) with a scoped Save / Discard / Cancel prompt; time out remote editor updates after 30 seconds without applying a late update.
- Warn before Generate replaces unsaved editor changes, offering Save, Discard, or Cancel; Save As preserves untitled work.
- Report failed Ask revision application while keeping the pending revision available for retry.
- Ask now prompts to save, discard, or cancel when the model or data editor has unsaved changes.
- Preserve unsaved data edits when applying a model-only GenAI revision.
- Show GenAI method import errors in the IDE for Generate and Ask requests.
- Ground concrete observable-mapping prompts with compiled column names for
  supplied model data, including tuple-indexed variables.
- Report SciPy/HiGHS MIP dual bounds in the model's objective sense, including
  any constant objective offset.
- Ignore invalid saved or runtime GenAI method keys (including Ask mode)
  rather than importing them as generator modules, and surface missing dependencies.
- Pass the OpenAI input content using the shared strategy helper's current
  parameter name.
- Remove temporary output files even when an atomic rename fails.

### Changed

- Separate interrupted-solve queue draining and solution output formatting to keep their control flow manageable.
- Refresh README code-complexity statistics from Lizard for the `pyopl` package, excluding `pyopl/genai`.
- Separate GenAI composer submit-button state updates from the panel refresh without changing interrupt behavior.
- Populate all highspy 1.16.0 option fields in `highs.json` with their default
  values, encoding infinite defaults as strings for conversion before passing
  options to HiGHS; require highspy 1.16
  so every populated option is supported.
- Display HiGHS MIP progress in the existing IDE bound chart using native
  solver callbacks, including objective-sense-aware bounds and node counts.
- Generate HiGHS solver code with highspy directly; rename the backend selector,
  generated result key, and code generator modules/classes from SciPy to HiGHS.
  Use native HiGHS settings (`output_flag`, `simplex_iteration_limit`,
  `mip_max_nodes`) instead of the former SciPy option names.
- Separate IDE exemplar search timers, generations and worker cleanup from the Tk dialog, and snapshot Save preparation inputs behind an explicit pending lifecycle.
- Make retrieved exemplar copies exclusive and clean up incomplete pairs without overwriting existing files; report search and copy failures in the dialog.
- Keep IDE GenAI revisions in typed pending state until explicit Apply, preserving the preview and cleaning up partial revision files on write failure.
- Share Generate and Ask request progress, provider/model snapshots, cancellation checks, and optional logger bridging while retaining their distinct results.
- Align GraphChain type stubs with multimodal prompt support in the implementation.
- Separate IDE settings parsing and persistence from Tk preference application while preserving the settings format.
- Centralize output-session creation and append mutations without changing session storage or UI behavior.
- Group IDE output-session history, snapshots, and fold state behind one in-file state object.
- Centralize session-list rename and viewing-selection updates without changing persisted metadata.
- Build and parse existing session-history JSON through the state owner while keeping disk I/O in the IDE.
- Route session snapshot and fold-state updates through state helpers, normalizing folds before restoring editor widgets.
- Move history create, append, remove, rename, select, and reset operations onto the in-file session-state object.
- Centralize IDE solver process and result-queue lifecycle in an in-file owner, including failed-start cleanup and stale-poll isolation.
- Validate solver worker message envelopes and success payloads before routing them to the IDE.
- Separate solver input preparation, queue-event routing, and Tk progress/log presentation.
- Separate comparison request validation and result formatting from IDE dialog widgets.
- Move model-comparison dialog state, process/queue cleanup, and cancellation into an in-file dialog owner.
- Group model/data editor paths, saved baselines, syntax errors, and highlight timers into independent in-file state records.
- Separate editor highlight ranges from Tk rendering and give find/replace its own in-file dialog owner.
- Route IDE bridge reads and writes through editor operations while validating both fields before mutation.
- Centralize GenAI visual attachments and rendered PDF cleanup in an in-file owner, preserving prompt snapshots.

### Removed

- Remove forwarding `OPLIDE` properties for editor, session, and solver state; callers now use the owning state objects.

## [v2.6.3] - 2026-11-08

### Added

- Add affine-observable mappings for projected MILP comparisons, including
	affine expressions over decision variables and indexed families grounded from
	supplied model/data instances.
- Add a versioned, round-trippable JSON format for observable mappings and
	parameter contracts, with mapping generation and reuse through the CLI, IDE,
	and MCP using a selected GenAI provider and model.
- Add regression fixtures for TSP, BM/PM, and service-route formulations,
	covering grounded projected equivalence and feasibility or objective
	counterexamples.

### Changed

- Extend projected MILP comparison from shared binary columns to solver-checked
	affine binary observables; compare feasible observable assignments and
	conditional objective values over each complete formulation.
- Keep indexed observable comparisons scoped to supplied instances. Data-free
	indexed mappings remain `unknown`, and generated mappings are inputs to the
	checker rather than equivalence evidence on their own.

### Fixed

- Preserve one-based indexing for inline list parameters that omit an explicit
	dimension declaration during computed-parameter and comprehension evaluation.
- Resolve list-backed parameter indices against their declared ranges or sets
	during set-comprehension and computed-parameter materialization, preserving
	zero-based, non-unit, sparse-set, and multidimensional indexing semantics.
- Treat observables over an infeasible complete model as vacuously satisfying
	the binary-range precondition, allowing bidirectional projection to report an
	empty-domain counterexample instead of an inconclusive result.
- Ground each side of an indexed observable mapping with its own binder names,
	allowing equivalent families to use alpha-renamed indices.
- Enforce symbolic family guards while grounding indexed observable mappings,
	excluding guarded-out tuples and rejecting mappings whose guards disagree.

## [v2.6.3] - 2026-09-27

### Added

- Support explicit interval domains on scalar and indexed numeric decision variables, including parameter-valued and iterator-dependent bounds.

### Fixed

- Reject nonnumeric or decision-variable-dependent explicit domain bounds during parsing instead of deferring invalid values to solver code generation.
- Include explicit decision-variable domains in Gurobi bound analysis so reified comparisons and not-equal constraints use valid interval-derived big-M values.

### Changed

- Rename the bounded-integer equivalence level from `presburger_proven` to `finite_domain_proven` to reflect its exhaustive finite-domain method accurately.
- Move the abstract, concrete, and algebraic model-equivalence backends into the `pyopl.equivalence` package; direct backend imports must use the new namespace.

### Removed

## [v2.6.2] - 2026-09-26

### Added

### Fixed

- Restore GenAI cost estimation by loading LiteLLM pricing from its stable main branch.
- Generate nested Gurobi `forall` loops for dependent iterator ranges, avoiding unbound iterator names in models such as BM and PM.
- Preserve precise comparison-option and report types in the MILP refusal-check runner.

### Changed

### Removed

## [v2.6.1] - 2026-09-22

### Added

### Fixed

- Assert relation, arithmetic, and termination metadata in every applicable MILP equivalence portfolio check.
- Require complete relation, scope, arithmetic, and termination metadata on abstract equivalence results.
- Align Python proof documentation with the current manuscript result numbering and named guarantees.
- Keep manuscript and supplementary reproduction references within the distributed MILP equivalence portfolio.
- Compare inline parameter definitions in indexed equivalence proofs and return an inconclusive result when index safety cannot interpret a declared domain.
- Validate indexed accesses inside `forall` constraint bodies during index-safety preflight.
- Narrow finite integer iterator ranges when a conditional branch excludes a range endpoint.
- Display unknown model-comparison outcomes as undetermined instead of non-equivalent in the IDE.
All notable changes to this project will be documented in this file.

### Changed

### Removed

## [v2.6.0] - 2026-09-22

### Added

- Added binder-aware indexed affine normalization for sums and pointwise constraints over named ranges and scalar sets, including nested and shadowed sum binders, exact conjunction filters, multidimensional arithmetic index expressions, and deterministic rewrite budgets.
- Added nested `forall` alpha-normalization and stable indexed-IR diagnostics that expose binder identities and canonical mismatch forms.
- Added dependent scalar ranges, free-binder and domain-dependency analysis, parameter-selected index applications, dependency-aware independent-binder reordering, and guarded sum fusion and splitting.
- Added uniform-schema proofs for distributive indexed affine rewrites, iterator renaming, and declaration renaming while preserving explicit `unknown` outcomes for unequal filters, nonlinear decision products, symbolic division, and rank or domain mismatches.
- Expanded batch-solve coverage across input validation, solver configuration, report serialization and resumption, progress events, worker cleanup, and headless progress-window outcomes.
- Added five exact-algebraic refusal regressions and a checked separating assignment for portfolio case 17; portfolio comparisons now assert expected scopes as well as statuses and method labels.
- Added public model-comparison options for retained-variable and parameter mappings, auxiliary partitions, and supported schema assumptions, together with relation, scope, arithmetic, correspondence, and termination metadata.

### Fixed

- Applied conjoined iterator filters and conditional branch guards when validating indexed accesses, avoiding false out-of-range errors for guarded indices.
- Unified provably unsafe index reporting across Gurobi and HiGHS IDE solves as concise `MODEL_ERROR` results without backend tracebacks or generic code-generation hints.
- Reported expected model-validation failures in the comparison result panel with concise repair guidance instead of opening a traceback error window.
- Rejected abstract equivalence proofs for provably out-of-range affine indices and reported unresolved data-selected index safety as unknown before schema matching.
- Made the portfolio case 17 regression self-contained so installed test suites do not depend on the undistributed portfolio directory.
- Updated batch-comparison test fixtures to use result dataclasses required by the shared report serializer, including checks for metadata and error recovery.
- Prevented symbolic alias division under merely nonnegative parameter assumptions, and reported incomplete mapping or implication searches as unknown rather than semantic differences.
- Normalized positive rational row content and admitted equalities into exact continuous projection, including objective equality on a retained equality set.
- Required valid, injective comparison mappings and explicit grounded auxiliary partitions; supplied abstract data now request instance comparison without a schema-isomorphism shortcut.
- Preserved both equality-implication certificates internally and added directional finite-domain counterexamples and explicit search-budget reporting.
- Preserved integer divisibility during abstract equivalence checking by retaining integer aliases for finite-domain enumeration unless integral reconstruction is established.
- Prevented double negation of compiled maximization objectives by recording whether a `LinearProblem` objective is already in minimization form.
- Required nonempty auxiliary domains before restricted projection and compared projected objectives on feasible retained assignments rather than by coefficient identity.
- Preserved target bounds in projected MILP equivalence checks and allowed enumeration to finish exactly at the assignment budget.
- Preserved infeasible fixed integer domains and explicitly mapped variables during concrete equivalence normalization, and handled constant inequalities without empty solver calls.
- Honored explicit parameter and variable mappings in abstract structural and automatic equivalence checks.

### Changed

- Refactored indexed equivalence mapping, affine normalization, index parsing, and binder analysis into focused helpers, removing all five complexity warnings without changing proof behavior.
- Refactored abstract and concrete equivalence orchestration into focused validation, proof-dispatch, and result-reporting helpers, removing all five complexity warnings without changing public behavior.
- Documented the abstract algebra backend as a literate paper companion, linking proof stages to named results and explaining arithmetic, certificate checks, and supported fragments without changing behavior.
- Clarified equivalence guarantees and numerical provenance in the manuscript and API documentation; independent certificate export/checking remains deferred. Updated the existing portfolio and removed aggregate capability rankings.
- Split algebraic mapping dispatch and affine-alias elimination into focused helpers to reduce cyclomatic complexity without changing proof behavior.
- Separated fixed-variable selection and slack-equality conversion from concrete equivalence elimination routines to reduce complexity without changing behavior.

### Removed

## [v2.5.0] - 2026-09-10

### Added

- Added regression coverage for ELM client configuration, generation dispatch, usage capture, and model discovery.
- Added ELM as an OpenAI-compatible generative provider using `ELM_API_KEY`, including model discovery in the API, CLI, MCP server, and IDE.
- Added portable Copilot instructions and skills for PyOPL model generation and model/data feedback workflows using PyOPL MCP validation without Rhetor MCP tools.
- Documented the purpose, workflows, validation tools, and setup of the portable Rhetor skills in the PyOPL user guide.

### Fixed

- Prevented collapsing an objective section in Rhetor from hiding the following `subject to {` block opener.

### Changed

- Expanded the PyOPL generation skill with bundled and user-supplied exemplar retrieval, image-assisted retrieval context, stable few-shot grounding across revisions, and explicit literate-modeling requirements.
- Added material-ambiguity clarification gates and explicit best-effort assumption handling to the PyOPL agent instructions and generation/review skills.

### Removed

## [v2.4.9] - 2026-08-26

### Added

### Fixed

- Preserved declared lower bounds when indexing inline array literals and Gurobi list-backed parameters, including zero-based ranges.

### Changed

### Removed

## [v2.4.8] - 2026-08-26

### Added

- Added `--progress` to `batch-solve` for a progress window with instance timing and a stop button.

### Fixed

- Replaced oversized GenAI and exemplar error-dialog tracebacks with concise, actionable messages while retaining detailed diagnostics in the output.
- Aligned the human-readable and machine-oriented PyOPL grammars with indexed tuple-set arrays, filtered integer-set comprehensions, and tuple-set values nested in `.dat` arrays.

### Changed

- Expanded the PyOPL grammar documentation with the implemented BNF, declaration and expression rules, semantic clarifications, backend limitations, and model/data examples.

### Removed

## [v2.4.7] - 2026-08-26

### Added

- Added regression coverage for compiler validation helpers, bound-expression arithmetic, condition splicing, convex extrema lowering, reserved names, missing model files, and Rhetor MCP/IDE bridge behavior.

### Fixed

- Displayed the same `PyOPL: compiling model...` status message before both Gurobi and SciPy compilation.

### Changed

- Recursively solved every ZIP folder containing one `.mod` file and one or more `.dat` files, recording per-instance errors without stopping other folders.
- Guided GenAI feedback and repair revisions to label objectives and constraints, add concise literate comments, and preserve existing model and data content unless changes are necessary.
- Clarified that a batch archive may contain one selected-solver settings file (`highs.json` or `gurobi.json`), whose settings apply to every model folder in the archive; settings are not configured per folder.
- Batch solve now writes result reports after each instance and resumes from existing partial reports.

### Removed

- Removed unused private delegation wrappers from the GenAI strategy modules.

## [v2.4.6] - 2026-08-25

### Added

- Returned SciPy/HiGHS MIP node count, dual bound, and optimality gap in solver statistics and displayed them in the solve progress summary.

### Fixed

- Returned solver statistics and any available incumbent solution when Gurobi or SciPy/HiGHS reaches its time limit, with a clear `TIME_LIMIT` status and message.

### Changed

### Removed

## [v2.4.5] - 2026-08-25

### Added

### Fixed

- Copied retrieved exemplars to name-prefixed, timestamped files under `tmp` so editing and saving cannot overwrite their sources.

### Changed

### Removed

## [v2.4.4] - 2026-08-25

### Added

- Added `pyopl.batch_solve` for solving ZIP archives containing one model and multiple data instances.
- Added `batch-compare` and `pyopl.batch_compare` for comparing matching data instances across two batch ZIP archives with abstract or concrete model equivalence.

### Fixed

- Forced retrieved exemplars to use Save As so editing and saving cannot overwrite the source model or data files.
- Allowed batch ZIP archives to contain their single `.mod` file below the archive root while continuing to ignore filesystem metadata entries.
- Required batch archive paths to end in `.zip`, preventing generated reports from overwriting an input with a report-file extension.
- Returned a nonzero CLI exit status when any batch instance reports an error or failure.

### Changed

- Added `--solver highs|gurobi` to batch solving, defaulting to HiGHS for consistency with the main PyOPL CLI.
- Expanded batch Markdown reports so each solver statistic is rendered in its own column.
- Avoided repeating `status` and `message` when solver statistics contain those fields.
- Integrated batch solving into the main `pyopl` CLI as `batch-solve` and removed its standalone CLI entry point.
- Shut down the exemplar-ranking model process gracefully when closing its dialog, avoiding leaked loky semaphore warnings on Python 3.13.

### Removed

## [v2.4.3] - 2026-08-25

### Added

- Added focused regression coverage for SciPy CSC variable-domain resolution, iterator unrolling, bound evaluation, expression emission, and Boolean dispatch helpers.
- Add searchable exemplar retrieval with isolated embedding searches.

### Fixed

- Isolated exemplar embedding searches in a dialog-scoped worker that preloads the model once, reuses it across searches, and shuts down with the dialog to prevent native shutdown crashes.
- Made immediate cancellation of exemplar retrieval close the dialog without waiting for the embedding worker to load.
- Corrected queue, callback, and test-mock annotations so the full project passes mypy.
- Simplified exemplar search polling by separating worker-result classification from UI dispatch.

### Changed

- Updated the Retrieve Exemplar dialog to show the selected problem description in a read-only pane and give the exemplar list a more compact column width.
- Changed exemplar description files from `.txt` to `.md` across packaged exemplars, retrieval, and newly saved triplets.

### Removed

## [v2.4.2] - 2026-08-24

### Added

- Added regression coverage for fully indexed Gurobi constraint names used in IIS reporting.
- Added standard Cut, Copy, and Paste Edit-menu commands, plus `Ctrl/Cmd+/` and `Ctrl/Cmd+.` shortcuts for toggling hash comments and `§` paragraph markers in the model and data editors.
- Added Edit-menu commands and `Ctrl/Cmd+]` and `Ctrl/Cmd+[` shortcuts for indenting and unindenting editor lines.

### Fixed

- Made comment and paragraph operations atomic for undo and preserve active multi-line selections.
- Ensured generated hash comments always begin at column zero while preserving indentation when uncommented.
- Ensured line-based editor commands respect Tk's end-exclusive multi-line selections.
- Preserved commented content indentation when removing paragraph markers.

### Changed

- Made the Rhetor File menu platform-appropriate by using the native macOS application-menu Quit command and retaining File-menu termination commands on Windows and Linux.
- Added platform-aware `Ctrl/Cmd+M` and `Ctrl/Cmd+D` accelerators and keyboard shortcuts for opening model and data files.

### Removed

## [v2.4.1] - 2026-08-24

### Added

- Added a three-tab review gate for saving GenAI-distilled exemplar descriptions with syntax-highlighted model and data previews.

### Fixed

### Changed

- Changed `Save Exemplar...` to generate descriptions without blocking the IDE, require explicit acceptance before atomically saving a triplet, and avoid storing raw session transcripts as exemplar descriptions.

### Removed

## [v2.4.0] - 2026-08-24

### Added

- Added a File menu command for saving the current model, data, and complete session as a working-directory RAG exemplar triplet.
- Added compile, alignment, and bounded repair validation for model/data revisions proposed by `generative_feedback`.
- Added Gurobi IIS diagnostics for infeasible solves, including conflicting linear and general constraints and variable bounds in the IDE output.

### Fixed

- Documented and scoped the Rhetor IDE bridge URL opening to its validated HTTP loopback endpoint for security scanning.
- Narrowed optional session snapshot hashes before dictionary lookup to satisfy static type checking.
- Invalidated newly selected session preview, session diff, and GenAI review tabs so their text paints without requiring mouse entry on macOS.
- Named unsaved model and data artifacts with a shared solve-time `tmp_YYYY-MM-DD_HH-MM-SS` basename.
- Added visual separation between solver statistics and the top-level solver message in IDE output.

### Changed

- Expanded default GenAI RAG retrieval to recursively include model/data/description triplets from an optional working-directory `opl_models` folder.
- Centralized `generative_feedback` so every GenAI strategy exposes one validated implementation.
- Deduplicated output-session model and data snapshots through content-addressed SHA-256 stores in `.pyopl_session`.
- Simplified IDE session-history restoration by isolating snapshot and artifact normalization.

### Removed

## [v2.3.0] - 2026-08-23

### Added

- Added regression coverage for exact continuous strict implications, nested syntax, and backend bound requirements.
- Added a tracked roadmap for implication parity and shared numerical-policy constants.
- Added right-associative nested implications and cross-backend parity tests for Boolean forms and all six integer comparison operators.
- Added shared affine interval utilities and regression coverage for interval containment, non-finite inputs, indexed aggregation, and bound-analysis exception handling.
- Added DOcplex cross-check coverage with environment-gated CPLEX runner configuration and a generic reproducibility roadmap for the dedicated tests.

### Fixed

- Fixed right-hand binary consequent generation for specialized Gurobi implication indicators and cleaned up DOcplex cross-check lint failures.
- Made Gurobi equality and composite implication antecedents biconditional, removed generic arbitrary big-M fallback, and added SciPy equality consequents.
- Lowered strict affine-to-binary implications exactly using Gurobi contrapositives and SciPy finite-bound rows, removing the continuous epsilon dead zone for supported on/off patterns.
- Rejected unsupported continuous comparison truth reification instead of silently approximating it with an epsilon-separated feasible set.
- Hardened SciPy big-M bound derivation for parser unary/parenthesized expressions, conservative indexed fallback bounds, non-finite values, and partially initialized metadata.

### Changed

- Consolidated runtime and development dependency declarations in `pyproject.toml`; CI and documentation now install from package metadata.

### Removed

- Removed the duplicate `requirements.txt` dependency manifest.

## [v2.2.0] - 2026-08-21

### Added

- Added drag-and-drop opening for model/data files and visual GenAI attachments in the IDE.
- Added line-number gutters and explicit `§` model-section folding to the model and data editors.

### Fixed

- Made `§` section folds include an immediately following brace block, including nested sections and blank paragraphs.
- Preserved folded `§` sections when line insertions or deletions shift their ranges in the IDE.
- Persisted folded sections for up to 100 recently edited files in the workspace-local `.pyopl_session` file.
- Disabled GenAI composer inputs and model/data editors while Generate or Ask requests are active.
- Restored the Solve menu's Stop lifecycle after the command was renamed and shortened its running label to "Stop".
- Corrected static typing for IDE drag-and-drop widget registration.

### Changed

- Documented model/data comment syntax and clarified the IDE-only semantics of `§` section markers in the PyOPL grammar.

### Removed

## [v2.1.0] - 2026-08-21

### Added

- Added MCP tools for reading and writing the live Rhetor IDE model and data editors.
- Expanded tuple-array declarations and tuple comprehensions.
- Added strict tuple schema validation and broader tuple feature coverage.
- Added additional boolean reification coverage for Gurobi code generation.

### Fixed

- Preserve syntax-error tracebacks in the IDE output history before the model compilation failure message.
- Prevented explicit MCP `null` editor updates from clearing or partially changing Rhetor IDE editor contents.
- Hardened tuple-array handling and tuple validation across solver backends.
- Solver results now report only variables declared in the PyOPL model, excluding linearisation auxiliaries.

### Changed

- Streamlined solver helper logic and improved boolean reification behavior.
- Simplified Gurobi boolean-expression code generation to reduce control-flow complexity.
- Renamed the IDE run-menu command to "Solve" for a more concise label.
- Corrected solver-settings template links and wording in the user guide.

## [v2.0.0] - 2026-08-21

### Added

- Added backend-native solver settings support for Gurobi and HiGHS.
- Added HiGHS solver output and improved solver timing and status reporting.
- Added filtered-iterator environment generation for more efficient sparse model compilation.
- Modularized IDE support, tuple-set helpers, and MILP equivalence proof helpers.

### Fixed

- Hardened compiler validation and boolean simplification helpers.
- Improved comprehension evaluation, computed parameter maps, iterator typing, and conditional rewriting.

### Changed

- Improved type annotations and code formatting across the modeling and equivalence helpers.

### Removed
