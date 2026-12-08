# Contributing to GridQuest-RL

Thank you for contributing! To keep Git history clean, auditable, and ready for our Team Contribution Log, every member follows these workflow rules.

---

## 1. Branch Naming

Always branch off an up-to-date `main` using `<type>/<issue-id>-<short-slug>`:

| Type | Use For | Example |
| :--- | :--- | :--- |
| `feat` | Environment, RL algorithms, renderer, evaluation code | `feat/5-value-iteration-agent` |
| `fix` | Bug fixes or numerical stability fixes | `fix/18-softmax-overflow` |
| `docs` | MDP diagrams, report sections, contribution log, slides | `docs/3-mdp-spec-diagram` |
| `test` | Evaluation suites, robustness benchmarks, unit tests | `test/8-baseline-evaluation` |
| `ci` | GitHub Actions workflows or linter configuration | `ci/16-python-matrix` |
| `refactor` | Code cleanup without changing behavior | `refactor/19-env-helpers` |
| `chore` | Governance, templates, dependencies | `chore/0-day0-bootstrap` |

Never push directly to `main`. `main` is protected by a GitHub Repository Ruleset requiring a Pull Request, **1 approving review**, and a passing **`Hygiene & Secret Scan`** check.

---

## 2. Conventional Commits

Use `<type>(<scope>): <imperative summary>` (under 72 characters, lowercase, no trailing period):

- `feat(env): implement 6x6 GridQuestEnv and exact transition model`
- `feat(dp): add multi-seed Value Iteration with residual logging`
- `test(eval): run 5-seed frozen-policy robustness benchmark`
- `docs(report): draft sections 3-4 for Q-Learning hyperparameters`

Avoid vague messages like `wip`, `update`, or `final fix`.

---

## 3. Issue-First Pull Requests & Circular Review Ring

1. Start every non-trivial task from a tracked GitHub Issue.
2. Keep PRs focused (aim for `< 400` lines when practical).
3. Fill out `.github/PULL_REQUEST_TEMPLATE.md` and include `Closes #<issue-number>` (or `Refs #<issue-number>`).
4. Request review from your designated **Circular Review Ring** partner:
   - `@AbooSalh` (`role:env`) → reviewed by `@Omaral-Mukhtar`
   - `@yomnaElmenawy` (`role:dp`) → reviewed by `@AbooSalh`
   - `@Abdullrahmanalkady-cmd` (`role:td`) → reviewed by `@yomnaElmenawy`
   - `@Mostafa-abozead` (`role:pg`) → reviewed by `@Abdullrahmanalkady-cmd`
   - `@Omaral-Mukhtar` (`role:eval-viz`) → reviewed by `@Mostafa-abozead`
5. Head branches are automatically deleted on merge.
6. After your PR merges, add a row with the PR link and artifact paths to [docs/CONTRIBUTION_LOG.md](docs/CONTRIBUTION_LOG.md).

---

## 4. Local Pre-Push Verification

Before pushing any branch, run:

```bash
ruff check .
pytest
```

And ensure:
- **Zero secrets:** No `.env` files, API keys, tokens, or `.pem`/`.key` files.
- **Zero personal PII:** Reference teammates by GitHub `@handle` only—never commit personal email addresses or phone numbers in public files, figures, or notebooks.
- **Zero university handouts:** Never commit course assignment PDFs (`*AIE322*.pdf`, `HANDOUT_*.pdf`).
