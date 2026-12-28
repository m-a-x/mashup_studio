---
trigger: glob
globs: "**/*.py, pyproject.toml, uv.lock"
description: "Strict Python 3.13 typing, immutable boundary dataclasses, exception chaining, and behavioral pytest rules."
---
# Python 3.13 Standards

- Annotate all public callables and attributes; prefer `collections.abc` and `typing.Protocol` in function parameters.
- Define cross-module payloads with `@dataclass(frozen=True, slots=True)`.
- Raise typed domain exceptions and chain causes with `raise DomainError(...) from err`.
- Write `@pytest.mark.parametrize` behavioral tests covering normal, boundary, and error inputs using `tmp_path` instead of mocking internal functions under test.
