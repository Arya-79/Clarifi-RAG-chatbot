"""
Tests for app.utils.file_utils.

Covers filename sanitization, PDF validation, file size checks,
and content hashing — the security-critical file handling layer.
"""

import pytest

from app.utils.file_utils import (
    compute_file_hash,
    sanitize_filename,
    validate_file_size,
    validate_pdf_content,
)
from app.utils.exceptions import FileTooLargeError, InvalidFileError


# =========================================================================
# sanitize_filename
# =========================================================================

class TestSanitizeFilename:

    def test_normal_filename(self):
        assert sanitize_filename("report.pdf") == "report.pdf"

    def test_spaces_replaced(self):
        result = sanitize_filename("my report 2024.pdf")
        assert " " not in result
        assert result.endswith(".pdf")

    def test_path_traversal_stripped(self):
        result = sanitize_filename("../../etc/passwd.pdf")
        assert ".." not in result
        assert "/" not in result
        assert result.endswith(".pdf")

    def test_special_characters_replaced(self):
        result = sanitize_filename("report<>|:*.pdf")
        assert "<" not in result
        assert ">" not in result
        assert result.endswith(".pdf")

    def test_missing_extension_added(self):
        result = sanitize_filename("report")
        assert result.endswith(".pdf")

    def test_very_long_filename_truncated(self):
        long_name = "a" * 300 + ".pdf"
        result = sanitize_filename(long_name)
        assert len(result) <= 200
        assert result.endswith(".pdf")

    def test_empty_string_returns_default(self):
        result = sanitize_filename("")
        assert result.endswith(".pdf")

    def test_directory_components_stripped(self):
        result = sanitize_filename("/home/user/docs/report.pdf")
        assert result == "report.pdf"

    def test_multiple_underscores_collapsed(self):
        result = sanitize_filename("my___weird___file.pdf")
        assert "___" not in result


# =========================================================================
# validate_pdf_content
# =========================================================================

class TestValidatePDFContent:

    def test_valid_pdf_passes(self, sample_pdf_bytes):
        # Should not raise
        validate_pdf_content(sample_pdf_bytes)

    def test_empty_bytes_rejected(self):
        with pytest.raises(InvalidFileError, match="empty"):
            validate_pdf_content(b"")

    def test_too_short_rejected(self):
        with pytest.raises(InvalidFileError, match="empty"):
            validate_pdf_content(b"AB")

    def test_non_pdf_rejected(self, non_pdf_bytes):
        with pytest.raises(InvalidFileError, match="valid PDF"):
            validate_pdf_content(non_pdf_bytes)

    def test_png_rejected(self):
        png_header = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
        with pytest.raises(InvalidFileError):
            validate_pdf_content(png_header)


# =========================================================================
# validate_file_size
# =========================================================================

class TestValidateFileSize:

    def test_small_file_passes(self, env_override):
        from app.config import get_settings
        get_settings.cache_clear()
        # 1 KB should be fine with a 10 MB limit
        validate_file_size(1024)

    def test_oversized_file_rejected(self, env_override):
        from app.config import get_settings
        get_settings.cache_clear()
        # 11 MB exceeds the 10 MB test limit
        with pytest.raises(FileTooLargeError, match="exceeds"):
            validate_file_size(11 * 1024 * 1024)


# =========================================================================
# compute_file_hash
# =========================================================================

class TestComputeFileHash:

    def test_deterministic(self):
        content = b"hello world"
        hash1 = compute_file_hash(content)
        hash2 = compute_file_hash(content)
        assert hash1 == hash2

    def test_different_content_different_hash(self):
        hash1 = compute_file_hash(b"hello")
        hash2 = compute_file_hash(b"world")
        assert hash1 != hash2

    def test_returns_hex_string(self):
        result = compute_file_hash(b"test")
        assert isinstance(result, str)
        assert len(result) == 64  # SHA-256 hex digest
        assert all(c in "0123456789abcdef" for c in result)
