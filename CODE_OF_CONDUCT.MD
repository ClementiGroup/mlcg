# Code of Conduct

This document describes how we expect people to behave in the `mlcg` community and how we work together on the repository. It has two parts:

1. **Community standards**: how we treat each other.
2. **Contribution rules**: how we keep the codebase healthy.

By opening an issue, commenting, or submitting a pull request, you agree to follow both.

---

## Part 1: Community standards

### Our pledge

We want participation in `mlcg` to be a respectful and harassment-free experience for everyone, regardless of age, background, disability, ethnicity, gender identity or expression, level of experience, nationality, appearance, race, religion, or sexual identity and orientation.

### Expected behavior

- Be respectful and patient, especially with newcomers.
- Give and accept constructive feedback gracefully. Critique the code, not the person.
- Assume good faith and ask for clarification before assuming a mistake was careless.
- Credit other people's work and ideas.
- Keep discussions on topic and technical.

### Unacceptable behavior

- Harassment, insults, personal attacks, or discriminatory language or jokes.
- Trolling, deliberately inflammatory or derailing comments.
- Publishing others' private information without permission.
- Sustained disruption of discussions or unwanted contact after being asked to stop.
- Any other conduct that would reasonably be considered inappropriate in a professional setting.

### Scope

This applies to all project spaces (issues, pull requests, discussions, reviews, and any official channel), and to individuals representing the project in public.

### Enforcement

Maintainers may edit or remove comments, close or lock issues and pull requests, and temporarily or permanently ban contributors for behavior that violates this document.

Report violations privately to the maintainers. Reports are handled confidentially, and reporters will not face retaliation.

Maintainers will respond with proportionate action: a private warning, a public correction, a temporary ban, or a permanent ban for serious or repeated violations.

---

## Part 2: Contribution rules

### 1. Keep your branch close to `main`

- **No branch should be more than 10 commits behind `main`.**
- Rebase on or merge `main` regularly so your branch stays within this limit.
- You can check how far behind you are with:
  ```bash
  git fetch origin
  git rev-list --count HEAD..origin/main
  ```
- A pull request whose branch is behind `main` must be updated before it is reviewed or merged. If a branch or pull request stays stale, the maintainers will first notify the author. If the author does not respond within 30 days, the maintainers may close it. You are welcome to reopen it after updating.

### 2. Branch rules

| Branch | Rule |
| --- | --- |
| `main` | Must always be **stable**: it installs, and tests and CI pass. Changes land only through reviewed pull requests with passing CI. No direct pushes and no force-pushes. |
| Personal / feature branches | May be **unstable** and work in progress. Their owner may rebase and force-push them. Don't push to someone else's branch without asking. |

- Branch names must start with one of the allowed prefixes: feat/, bugfix/ or cleanup/, followed by a short description (for example feat/radius-graph-cutoff, bugfix/triclinic-wrap, cleanup/remove-torchscript). Branches with any other name will not be accepted for merge.
- Open a **draft pull request** while the work is unfinished, and mark it ready for review only when it meets the rules in this document.
- Merging into main is protected: a pull request can only be merged when all CI checks, formatting checks and the branch name check pass, and at least one maintainer has approved it.

### 3. New code needs tests

- Any pull request that **adds new code or features** must include tests for it.
- Any prominent **bug fix** should include a "regression" test that fails without the fix. We reserve the right to demand such a test.
- Tests must pass locally and in CI before review.
- Exceptions are typically documentation changes, typo fixes, pure refactors already covered by existing tests, and trivial changes. If you think your change doesn't need tests, say why in the pull request and the maintainers will decide.

### 4. Keep pull requests small: one topic each

- Please avoid giant pull requests. Whenever possible, **split work into separate pull requests by topic**: a single feature, bug fix, or refactor each.
- **A pull request that covers more than one topic must be split.** Reviewers may ask the author to do so, and the pull request may stay on hold until it is split. Splitting can be done by opening additional branches and pull requests from the original one.
- Keep refactoring and formatting changes separate from functional changes.
- Give each pull request a **clear title** and a description that explains **what** changed and **why**, and link related issues.
- Mention any breaking changes or deprecations explicitly.
- If a large change can't reasonably be split, explain why in the description, and discuss the plan with the maintainers beforehand (for example in an issue).

---

## Attribution

The community standards are inspired by the [Contributor Covenant](https://www.contributor-covenant.org), version 2.1, which is available under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license.