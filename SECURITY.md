# Security Policy

## Intended deployment

This service is designed for loopback or a trusted private network. It does not implement authentication, authorization, rate limits, quotas, CSRF protection, or multi-tenant isolation.

Do not expose the coordinator or Studio directly to the public internet. If remote access is required, place it behind an authenticated reverse proxy, restrict network reachability, use TLS, and enforce request/body/time limits.

## Sensitive runtime data

Prompts, uploaded first/last frames, output videos, handoff tensors, logs, state files, process commands, and telemetry can reveal user content or deployment details. Keep runtime directories outside the Git repository, apply restrictive permissions, and define a retention policy.

## Model artifacts

Use `scripts/verify-assets.py` after download. The coordinator requires its verification marker, but operators remain responsible for obtaining artifacts from trusted sources and complying with their licenses.

## Filesystem boundaries

The implementation rejects traversal in bundle IDs and output paths. Do not weaken these checks. Run the service under a dedicated unprivileged account with write access only to its data directory and ComfyUI model-link directory.

## Reporting a vulnerability

Please use GitHub's private security advisory feature for this repository. Do not include private prompts, model outputs, access tokens, hostnames, or network addresses in a public issue.
