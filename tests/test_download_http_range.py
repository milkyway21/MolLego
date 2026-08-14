"""Tests for the resumable official-artifact downloader."""

import pytest

from scripts.download_http_range import parse_content_range


def test_parse_content_range():
    assert parse_content_range("bytes 10-19/100") == (10, 19, 100)
    with pytest.raises(ValueError, match="Content-Range"):
        parse_content_range("10-19/100")
