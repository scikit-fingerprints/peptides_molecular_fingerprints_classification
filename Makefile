.PHONY: setup

setup:
	@# check if uv is installed
	@uv --version >/dev/null 2>&1 || (echo "uv is not installed, please install it" && exit 1)
	uv sync --all-groups
	uv run pre-commit install
