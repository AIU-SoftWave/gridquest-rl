# Security Policy

## Supported Versions

This repository is an academic Reinforcement Learning benchmark developed on the `main` branch.

## Reporting a Vulnerability or Accidental Secret Exposure

- **Do not** open a public GitHub issue containing sensitive tokens, credentials, or personal information.
- Contact the repository maintainer (`@AbooSalh`) privately or use GitHub's **Private Vulnerability Reporting** tab if enabled.
- If a secret is accidentally pushed to a branch:
  1. Revoke/rotate the exposed credential immediately.
  2. Notify `@AbooSalh` so git history can be purged cleanly before merging.
  3. Verify `gitleaks` passes with zero findings on the cleaned branch.
