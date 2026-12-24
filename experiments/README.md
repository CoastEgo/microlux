# Experiment decisions

Each entry records a decision, the alternatives tested, the evidence and
its limits. Follow the linked [algorithm notes](../notes/) for derivations.
When later experiments change a decision, link the new evidence from the
earlier record so the original comparison stays interpretable.

| Date | Question | Decision |
| --- | --- | --- |
| 2026-12-24 | [How should linear limb darkening be integrated?](2026-12-24-adaptive-limb-darkening.md) | Use adaptive disks by default for the built-in linear law. Keep fixed annuli available for reproducibility and custom profiles. |
| 2026-12-24 | [How should weak linear profiles be sampled?](2026-12-24-weak-limb-darkening.md) | Floor the sampling weight at 0.4 to resolve the coefficient derivative near zero. |
