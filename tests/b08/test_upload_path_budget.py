"""Path budgets cover both snapshots."""

from pathlib import Path

import pytest

from knowledge_weaver.api import upload_staging as staging


def test_utf16_budget_uses_longer_snapshot(tmp_path: Path) -> None:
    long = tmp_path / "📄pdf"
    assert staging._filename_budget(long, tmp_path) == (
        258 - len(str(tmp_path).encode("utf-16-le")) // 2 - 6
    )
    assert staging.staged_upload_filename("CONtext.pdf", limit=7) == "_CO.pdf"
    assert staging.staged_upload_filename("x" * 150 + ".pdf", limit=16) == "x" * 12 + ".pdf"


@pytest.mark.skipif(staging.os.name != "nt", reason="Windows MAX_PATH")
def test_long_pdf_path_and_rollback(tmp_path: Path) -> None:
    stage = tmp_path / ("a" * (190 - len(str(tmp_path)))) / "pdf"
    stage.mkdir(parents=True)
    staging.stage_single_file(stage, "b" * 150 + ".pdf", b"before")
    (pdf,) = stage.iterdir()
    assert pdf.suffix == ".pdf" and len(pdf.name) < 96
    with pytest.raises(ValueError, match="staging path too long"):
        staging.stage_single_file(stage, "x." + "a" * 90, b"bad")
    assert pdf.read_bytes() == b"before"
