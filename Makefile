PY = python3
NAME = src
ARGS=

## Install project dependencies
install:
	uv sync

## Execute the main script of your project
run:
	uv run $(PY) -m $(NAME) $(ARGS)

## Run the main script in debug mode using Python's built in debugger
debug:
	uv run $(PY) -m pdb $(NAME)

one:
	make run --function_definition data/input/functions_definition.json --input data/input/function_calling_tests.json

two:
	make run --function_definition data/input/functions_definition_private.json --input data/input/function_calling_tests_private.json

	
## Remove build artifacts
clean:
	@echo "Cleaning caches..."
	@find . -type d \( -name '__pycache__' -o -name '.mypy_cache' -o -name '.pytest_cache' \) -prune -exec rm -rf {} +

## Remove build artifacts and virtual environment
fclean:
	@echo "Cleaning caches..."
	@find . -type d \( -name '__pycache__' -o -name '.mypy_cache' -o -name '.pytest_cache' \) -prune -exec rm -rf {} +
	@echo "Removing venv..."
	@rm -rf .venv

## Check code style with flake8 and mypy
lint:
	@echo "Checking standard coding..."
	@uv run flake8 .
	@echo "\nChecking static type..."
	@uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

## Check code style with flake8 and mypy --strict
lint-strict:
	@echo "Checking standard coding..."
	@uv run -m flake8 .
	@echo "\nChecking static type strictingly..."
	@uv run -m mypy . --strict

.PHONY: install run debug clean fclean lint lint-strict