# Security

Browser output binds to `127.0.0.1` by default. For remote viewing, keep that default and forward the port with SSH:

```bash
ssh -L 8080:127.0.0.1:8080 user@detector-host
```

Open `http://127.0.0.1:8080` locally. To share directly on a trusted network, explicitly pass `--web-host 0.0.0.0`. Direct sharing has no authentication or TLS; anyone who can reach the port can view the camera or screen. Do not expose it to the public internet.

PyTorch checkpoints may execute code when loaded. Use trusted checkpoints and a dedicated Python environment. Metadata sanitization does not certify a model as safe to execute.

Keep API tokens in local credential stores or environment variables. Do not commit credentials, personal datasets, screen recordings, or private training logs. Ignore rules do not remove files already tracked in Git.

For a suspected credential exposure, revoke the credential through its provider and remove it from every published branch and tag. Report vulnerabilities privately using GitHub private vulnerability reporting if enabled; do not include secrets in a public issue.
