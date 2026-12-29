# Working on PANDA

These instructions apply throughout the repository. The distribution is `panda-md`, the Python import is
`panda_md`, and the CLI is `panda`. Run commands from the repository root.

## Development

- Start with `git status --short --branch`. Preserve the user's edits and keep the diff focused on the task.
- Use `uv sync --all-extras` for development. Keep the code compatible with Python 3.10 and the CI matrix in
  [.github/workflows/ci.yml](.github/workflows/ci.yml). Write code, docstrings and documentation in English.
- Use the public API from `panda_md` in examples. Keep `src/panda_md/core/` independent of concrete pore types,
  trajectory readers and plotting. Keep MDAnalysis and Matplotlib optional.
- Check [tests/README.md](tests/README.md) for the suite covering the change. Add a regression test when correcting
  a numerical result or a model's existence limits.

## Scientific models

- Read [the extension guide](docs/manual/guide/extending.md) and a neighbouring implementation before adding a
  morphology. Use the pore's registration decorator and ensure the new module is imported by the pore package.
- Keep public contact angles in degrees and internal angles in radians. Public lengths are in nm. Model coordinates,
  wall-layer thickness `delta` and profile shift use the pore's characteristic size. Respect each shape's frame.
- For a slit of unit width, the accessible gap is `1 - 2 * delta`. The fitted volume fraction `phi` uses the full
  pore volume. Check rectangular cells as well as square bases when deriving slit formulas.
- Check feasibility, limiting cases and the density range. The integral of the normalized model profile must equal
  `phi * geometry.profile_integral()`. For surface changes, verify both areas against independent geometry or
  quadrature and check the effect on stability diagrams.
- Document the domain and source of a formula. Preserve explicit errors for unsupported regimes. Treat reference
  data in `tests/regression/data/` and `tests/md/data/` as fixed inputs. Investigate discrepancies before changing
  reference values or tolerances.

## Examples and reproducibility

- Keep examples runnable from a checkout using the documented dependencies. Resolve TOML input and output paths
  relative to the settings file. Keep generated results out of Git and check that required NPZ inputs are tracked.
- For the CPC roll examples, follow [examples/README.md](examples/README.md) and the [MD instructions](examples/roll_md/README.md).
  Compare the angle fitted to the mean profile and the mean of the individual angles separately. The article reports
  the sample standard deviation across blocks. The CLI summary reports the standard error of the mean.
- Update the matching `examples/build_*_notebook.py` when changing generated notebook cells. Verify the notebooks
  with `tests/test_examples.py`.

## Verification

Run focused tests first. After setting up the environment, use the relevant commands below.

```sh
uv run --no-sync pytest tests/contract/test_shapes.py tests/regression/test_reference_formulas.py
uv run --no-sync pytest tests/test_examples.py
uv run --no-sync black . -l 120 --check
uv run --no-sync ruff check
uv run --no-sync mypy
uv run --no-sync pytest
uv run --group docs mkdocs build --strict
uv build
```

For packaging changes, check the wheel in isolation as in the CI build job. Report the commands run, relevant
failures and skips, and any unverified results. Local checks cover the interpreter and dependencies used for that run.

## Git and releases

- Keep two long-lived branches. Develop on `dev` and use `main` for releases. Start from an up-to-date
  `dev` and check for incoming changes before pushing. Review the diff and stage only relevant files.
  `make push` stages the entire checkout, commits and pushes in one step.
- Push changes to `dev` and open a PR from `dev` into `main`. CI runs on pushes to both branches and on PRs.
  Wait for all checks on the latest revision to pass before merging. Keep `dev` after the merge and
  fast-forward it to `main` before the next change. Avoid direct pushes to `main`.
- Commit, push, open or merge a PR, and publish a release only when authorized for that action.
- For a release, check the version in `pyproject.toml`, the release date and version in `CITATION.cff`, and
  `CHANGELOG.md`. Pushing a `vX.Y.Z` tag triggers publication to PyPI after CI. A manual run targets TestPyPI.
  See [.github/workflows/publish.yml](.github/workflows/publish.yml).
