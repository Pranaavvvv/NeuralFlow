"""Core AutoML engine: profiling, preprocessing, model search, tuning and evaluation.

Everything here is plain scikit-learn and has no dependency on Redis, Celery or LLMs,
so it can be unit-tested and benchmarked in isolation.
"""
