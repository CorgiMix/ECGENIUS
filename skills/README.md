# Skills

One folder per finding, each with a `SKILL.md` (Hermes / agentskills.io format): which ECG Tools API
endpoints to call, the decision criteria, the Jev question, and when to answer "can't tell".

Hermes loads this folder through `skills.external_dirs` in `.hermes/config.yaml`.
Skills change only through the gated learning loop, so every version is a git commit.
