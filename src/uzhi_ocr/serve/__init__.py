"""Uzhi-OCR stateless HTTP serving layer (canonical `POST /parse`)."""

from __future__ import annotations

from uzhi_ocr.serve.app import create_app

__all__ = ["create_app"]
