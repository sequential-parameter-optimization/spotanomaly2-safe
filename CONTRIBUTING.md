<!--
SPDX-FileCopyrightText: 2026 bartzbeielstein
SPDX-License-Identifier: AGPL-3.0-or-later
-->

# Contributing to spotanomaly2-safe

Thank you for your interest in contributing to spotanomaly2-safe! This document provides guidelines and requirements for contributing to the project.

## Code of Conduct

We are committed to providing a welcoming and inclusive environment for all contributors. Please treat all community members with respect.

## Getting Started

### Prerequisites

- Python 3.13 or later
- uv package manager (install with `curl -LsSf https://astral.sh/uv/install.sh | sh`)

### Development Setup

1. Clone the repository:

```bash
git clone https://github.com/sequential-parameter-optimization/spotanomaly2-safe.git
cd spotanomaly2-safe
```

2. Create and activate the virtual environment:

```bash
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install the project with development dependencies:

```bash
uv sync
```

4. Run the test suite to verify setup:

```bash
uv run pytest tests/ -v
```

## Building the Package

To build the source and binary distributions (wheels):

```bash
uv run python -m build

ls -lah dist/
```

## Coding Standards

All contributions must adhere to the following standards:

### Code Formatting

- Code style & linting: [Ruff](https://github.com/astral-sh/ruff) (enforced)
- Type checking: [ty](https://github.com/astral-sh/ty)

Run formatting tools before committing:

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check .
```

### Documentation Style

- Docstrings: Google style format
- All public functions, classes, and modules must have comprehensive docstrings
- Include type hints in function signatures
- Include usage examples in docstrings where applicable

Example:

```python
def score(self, residuals: np.ndarray) -> np.ndarray:
    """Compute anomaly scores for the given residuals.

    Args:
        residuals: Array of shape (n_samples, n_features) containing
            the residuals (y_true - y_pred) to score.

    Returns:
        np.ndarray: Array of shape (n_samples,) with anomaly scores.

    Raises:
        ValueError: If residuals contain NaN or Inf values.

    Examples:
        >>> scorer = KMeansAnomalyScorer(n_clusters=3)
        >>> scorer.fit(train_residuals)
        >>> scores = scorer.score(test_residuals)
    """
```

### SPDX License Headers

All source files (Python, YAML, etc.) must include SPDX headers at the top:

```python
# SPDX-FileCopyrightText: <year> <your name>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Module docstring."""
```

The project uses REUSE compliance for license tracking. Run the REUSE check:

```bash
uv run reuse lint
```

## Testing Requirements

All contributions must include tests covering new functionality:

- Write tests in `tests/` directory following the existing naming convention: `test_*.py`
- Use pytest as the testing framework
- Aim for high code coverage (minimum 80% for new code)
- Run tests before submitting a pull request:

```bash
uv run pytest tests/ -v --cov=spotanomaly2-safe
```

Test files should also include SPDX headers and follow the same style guidelines.

## Type Hints

Python 3.13+ type hints are encouraged for all new code. Use precise types to improve IDE support and catch errors early:

```python
def process_data(values: list[float], threshold: float | None = None) -> dict[str, int]:
    """Process a list of values."""
    pass
```

## Commit Messages

This project uses Semantic Versioning and Conventional Commits for automatic changelog generation.

Commit message format:

```
<type>(<scope>): <subject>

<body>

<footer>
```

Types (required):
- feat: A new feature
- fix: A bug fix
- docs: Documentation changes only
- style: Changes that do not affect code meaning (formatting, SPDX headers)
- refactor: Code change that neither fixes a bug nor adds a feature
- perf: Performance improvements
- test: Test additions or changes
- chore: Changes to build system, dependencies, or other non-code changes

Example:

```
feat(scoring): add GMM scorer with BIC/AIC model selection

Implement GMMScorer class with automatic component selection
via BIC or AIC minimisation and per-channel contribution explanations.

Closes #12
```

## Pull Request Process

1. Create a feature branch from `develop`:

```bash
git checkout -b feat/your-feature-name
```

2. Make your changes and commit with conventional commit messages
3. Ensure all tests pass and code standards are met
4. Create a Pull Request against the `develop` branch
5. PR description should clearly explain:
   - What problem it solves
   - How the solution works
   - Any breaking changes

Pull Request title should follow the conventional commit format.


## Safety-Critical Standards

This is a safety-critical library. Contributions must maintain:

- Deterministic behavior (same input = same output, bit-level reproducible)
- Fail-safe operation (explicit errors, no silent failures)
- Auditability (white-box code, clear logic, comprehensive tests)
- Minimal dependencies (no unnecessary external packages)

Any changes that affect these properties must be clearly documented and justified in the PR.

## Reporting Issues

Before reporting a bug:

1. Check existing issues to avoid duplicates
2. Run the latest version to confirm the bug persists
3. Include reproduction steps, expected behavior, and actual behavior

Security issues should not be reported in public issues. Email security concerns directly to bartzbeielstein.

## License

By contributing to spotanomaly2-safe, you agree that your contributions are licensed under AGPL-3.0-or-later. Include the SPDX header in all new files you create.

## Questions?

- Check existing issues and discussions on GitHub
- Read the [Model/Method Card](MODEL_CARD.md) for system design details

Thank you for contributing to spotanomaly2-safe!
