from pathlib import Path

from scripts.audit_public_repo import audit_repository


def test_repository_contains_no_private_or_large_tracked_files():
    findings = audit_repository(Path.cwd())
    assert findings == []
