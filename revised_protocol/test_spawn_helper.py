"""Tiny helper: validates ProcessPoolExecutor spawn + function pickling.

Mirrors the production launch mode (python -m xai_analysis ...), where worker
functions live in an importable module rather than __main__.
"""
import os


def ping(task):
    return (task, os.getpid())
