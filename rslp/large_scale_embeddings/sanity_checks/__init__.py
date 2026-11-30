"""Sanity checks for a finished embeddings store.

Samples tiles worldwide and measures whether the embeddings are well formed
(stage 1), well spread (stage 2), predictive of things they should know
(stage 3), and still predictive on a region they never saw (stage 4). Each
measurement is compared against a gate, and the gates that failed are listed at
the end of the run.

See README.md in this directory for what every check measures and why its gate
sits where it does.

Usage:
    python -m rslp.large_scale_embeddings.sanity_checks --output results.json
"""
