# Contributing to TraceMind

First off, thank you for considering contributing to TraceMind! It's people like you that make open-source software great.

TraceMind aims to be the standard open-source root-cause engine for LLM and agent systems. We welcome contributions from everyone, whether it's fixing bugs, adding new features, improving documentation, or optimizing performance.

## Getting Started

1. **Read the Docs:** Familiarize yourself with the architecture and core concepts by reading the `docs/` folder, especially the ADRs (Architecture Decision Records).
2. **Find an Issue:** Look for issues tagged `good first issue` or `help wanted` in the GitHub issue tracker.
3. **Discuss Before Building:** If you plan to add a major feature, please open an issue to discuss the design with the maintainers before writing code. This saves everyone time!

## Local Development Setup

```bash
git clone https://github.com/DARREN-2000/TraceMind && cd TraceMind
python3 -m unittest discover -s tests    # no dependencies needed
```

There is no install step and no test dependency. If a change requires one, that is a design discussion before it is a pull request (see ADR-0002).

## Ground Rules

1. **The runtime stays dependency-free.** `tracemind/` imports the standard library only. Optional integrations may import third-party packages lazily, inside the function that needs them.
2. **Never let telemetry break the caller.** Anything on the export path catches its own exceptions. If you add a code path that can raise inside `end_span`, add a test that proves the application still runs when it does.
3. **Statistical claims need falsification tests.** New analysis must ship with both a planted-signal test (it finds a known cause) and a null test (it stays quiet when there is nothing there). A test that only confirms the happy path does not count.
4. **Document the trade, not just the choice.** If a change involves a real tradeoff, add an ADR to `docs/adr/` with a Consequences section that names the downside honestly.

## Pull Request Process

1. **Fork the Repo:** Create a fork and clone it locally.
2. **Branch Naming:** Create a branch for your feature or bug fix (e.g., `feature/awesome-scorer` or `fix/telemetry-bug`).
3. **Write Code & Tests:**
   - Ensure your code follows the existing style (`ruff check tracemind tests` and `mypy tracemind`).
   - Test names should read as claims (e.g., `test_confounded_dimensions_are_reported_not_ranked`).
4. **Submit a PR:**
   - Fill out the provided Pull Request Template completely.
   - Link any relevant issues.
   - Wait for CI checks (GitHub Actions) to pass.
5. **Code Review:** A maintainer will review your code. We may request changes. Please be responsive!

## Adding a Scorer

```python
@register("my_scorer")
def my_scorer(output, case):
    return _result("my_scorer", score, case, explanation="why this score")
```

Scorers must be pure, must never raise (the runner isolates them, but do not rely on it), and must put anything a human would need for debugging into the explanation.

## Community

If you have questions, please start a [GitHub Discussion](https://github.com/DARREN-2000/TraceMind/discussions).

Thank you for contributing!
