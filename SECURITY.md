# Security Policy

## Supported versions

| Version | Supported |
|---|---|
| 0.2.x | ✅ |
| < 0.2 | ❌ |

## Reporting a vulnerability

Please **do not open a public issue** for security problems. Instead, use
[GitHub private vulnerability reporting](https://github.com/Muhammad-Hamza-dev-1899/swarmtrace/security/advisories/new)
and include:

- the affected version or commit,
- steps to reproduce (a minimal dataset or config if relevant),
- the impact you expect (e.g. code execution, path traversal, denial of service).

You should receive an acknowledgement within a few days. Once a fix is ready we will publish a
release and credit you in the changelog unless you prefer otherwise.

## Scope notes

- SwarmTrace reads local CSV/YAML files and serves a local Streamlit dashboard. Treat input
  data as untrusted: the HTML report and dashboard escape post text, and issues that let a
  crafted dataset execute script in the report or dashboard are in scope.
- The Docker image runs as a non-root user. Container escapes or privilege issues in our image
  configuration are in scope; vulnerabilities in upstream base images should be reported
  upstream.
- **Detection evasion is not a security vulnerability.** Ideas for making campaigns harder to
  detect are welcome as research discussions, framed defensively.
