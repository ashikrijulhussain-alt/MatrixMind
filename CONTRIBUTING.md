# Contributing to MatrixMind

MatrixMind values mathematical clarity, numerical correctness, reproducibility, and honest reporting.

## Code expectations
- Use type hints and concise docstrings.
- Validate public inputs and raise clear exceptions.
- State assumptions and supported input shapes.
- Prefer deterministic tests.
- Compare numerical results with trusted references.
- Avoid unnecessary dependencies.

## Research contributions
Include a precise problem statement, relevant prior work, mathematical assumptions and derivation, a falsifiable hypothesis, baseline methods and metrics, reproducible experiments, and limitations.

## Development checks
```bash
python -m pip install -e ".[dev]"
pytest -q
ruff check .
```

Do not describe an experimental method as novel or superior unless evidence supports that statement.
