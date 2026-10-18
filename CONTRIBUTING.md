# Contributing

Thank you for your interest in contributing to LINE AI Notebook.

## Reporting Issues

If you find a bug, please create a GitHub Issue and include:

- A clear description
- Steps to reproduce
- Expected behavior
- Actual behavior
- Environment information

## Pull Requests

Before submitting a pull request:

1. Keep changes focused.
2. Add or update tests when appropriate.
3. Update documentation if behavior changes.
4. Ensure existing tests pass before submitting.

## Development

Install dependencies:

```bash
pip install -e ".[dev]"
```

Run tests:

```bash
pytest
```

Start the development server:

```bash
uvicorn app.main:create_app --factory --reload
```