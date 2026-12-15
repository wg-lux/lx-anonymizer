MATURIN_BIN ?= maturin
PYTHON_BIN ?= python
PYPI_DIST_DIR ?= dist
# Local Nix/Zig builds link against the host glibc. Release wheels are built
# in CI with a manylinux container and can use the stricter manylinux target.
PYPI_COMPATIBILITY ?= manylinux_2_34
ZIG_PLATFORM ?= $(shell rustc -vV | sed -n 's/^host: //p')

pypi-wheel:
	@echo "Building the lx-anonymizer wheel with its native extension..."
	@mkdir -p $(PYPI_DIST_DIR)
	# Unset the Nix-specific platform override to let Maturin/Zig do their job
	unset _PYTHON_HOST_PLATFORM CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER; \
	$(MATURIN_BIN) build --release --locked \
		--zig \
		--target $(ZIG_PLATFORM) \
		--compatibility $(PYPI_COMPATIBILITY) \
		--out $(PYPI_DIST_DIR)

pypi-sdist:
	@mkdir -p $(PYPI_DIST_DIR)
	$(MATURIN_BIN) sdist --out $(PYPI_DIST_DIR) $(PYPI_MATURIN_ARGS)

pypi-clean:
	@rm -rf $(PYPI_DIST_DIR) build *.egg-info
	@echo \"Cleaned dist/build artifacts\"

package:
	@make pypi-clean
	@make pypi-wheel
	@make pypi-sdist

.PHONY: lint-structure test-structure
lint-structure:
	$(PYTHON_BIN) scripts/lint_structure.py

test-structure: lint-structure
	.devenv/state/venv/bin/pyright
	uv sync --extra dev
	uv run pytest tests/test_lint_structure.py -q
