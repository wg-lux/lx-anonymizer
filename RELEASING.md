# Releasing LX Anonymizer

This is a maintainer procedure, not an end-user installation guide. Start with
the [root README](README.md) for installation and the
[documentation index](docs/README.md) for related developer guidance.

This guide describes how to cut a new release to PyPI and GitHub.

## Prerequisites

Use Python 3.12, Rust with Cargo, and uv. Configure PyPI Trusted Publishing
for the `pypi` environment and `publish.yml` workflow. Release wheels and
the source archive share the root Maturin project.

## Release checklist

1. Update `CHANGELOG.md` and verify the installation examples in `README.md`.
2. Run the preflight checks from the repository root.

   ```bash
   uv sync --extra dev
   uv run pyright
   uv run python scripts/lint_structure.py
   uv run pytest -m "not gpu"
   artifacts=$(mktemp -d)
   uv build --out-dir "$artifacts"
   uvx twine check --strict "$artifacts"/*.whl "$artifacts"/*.tar.gz
   python scripts/audit_distribution.py "$artifacts"/*.whl "$artifacts"/*.tar.gz
   ```

3. Commit the release notes and run [Release](.github/workflows/publish.yml)
   with a blank version to verify the candidate without publishing. Check
   that all four platform wheels pass the installed extension and model
   checks and that Linux can rebuild a wheel from the source archive.
4. Merge the version change into `prototype` and wait for the daily
   promotion (or run it by hand) until `main` contains it, as described in
   the [branching strategy](BRANCHING.md#releases). Then push the matching
   `vX.Y.Z` tag on the commit `main` points to, to publish the verified
   artifacts.
   Do not dispatch Release with a version: that commits directly to the
   selected branch.
5. Create the GitHub release from that tag and the changelog entry. Use
   the artifacts from the publishing run for any attachments.
