# -*- coding: utf-8 -*-
"""Unified bundle: canonical ``PGMGAT`` entry (implementation lives in ``pg_mgat_core``)."""

from __future__ import annotations

from typing import Any

from pg_mgat_core import PGMGAT


def build_model(**kwargs: Any) -> PGMGAT:
    return PGMGAT(**kwargs)


__all__ = ["PGMGAT", "build_model"]
