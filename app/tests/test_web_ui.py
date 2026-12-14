"""UI integration tests and strict 4-color palette enforcement tests."""

from __future__ import annotations

import pathlib
import re

from streamlit.testing.v1 import AppTest

from helpers import StubPipeline, jpg_bytes, unit_vec
from src.settings import PALETTE
from src.sorting_pipeline.pointer_vault import VaultManager

ALLOWED_HEX = {v.upper() for v in PALETTE.values()}
APP_PATH = str(pathlib.Path(__file__).resolve().parent.parent / "app.py")


def test_strict_four_color_palette_across_project() -> None:
    root = pathlib.Path(__file__).resolve().parent.parent
    hex_pat = re.compile(r"#[0-9a-fA-F]{3,8}\b")

    found: set[str] = set()
    scan_paths: list[pathlib.Path] = [
        root / "app.py",
        root.parent / ".streamlit" / "config.toml",
        root / "styles.css",
    ] + list((root / "src").rglob("*.py"))

    for path in scan_paths:
        if not path.is_file():
            continue
        for match in hex_pat.findall(path.read_text()):
            found.add(match.upper())

    assert len(found) <= 4, f"Exceeded 4-color cap: {found}"
    assert found.issubset(ALLOWED_HEX), f"Unexpected colors outside 4-color palette: {found - ALLOWED_HEX}"


def test_streamlit_empty_and_populated_navigation_flows(tmp_path: pathlib.Path, monkeypatch) -> None:
    vault_dir = tmp_path / "vault"
    monkeypatch.setenv("FACEVAULT_DIR", str(vault_dir))
    # The UI test never loads the face models, so skip the first-run download screen
    import src.pretrained_models.insightface_models as models
    monkeypatch.setattr(models, "models_ready", lambda *args, **kwargs: True)

    # 1. Empty vault renders both nav views cleanly
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert len(at.exception) == 0
    assert [b.label for b in at.button[:2]] == ["People", "Ingest"]

    for nav_key in ("nav_Ingest", "nav_People"):
        at.button(key=nav_key).click().run()
        assert len(at.exception) == 0
        assert len(at.error) == 0

    # 2. Populated vault: open person -> photo card shows a Delete button
    vault = VaultManager(vault_dir=vault_dir)
    stub = StubPipeline({0: [(unit_vec(7), True), (unit_vec(8), True)]})
    vault.ingest_items([("group_sample.jpg", jpg_bytes(size=160))], pipeline=stub)  # type: ignore[arg-type]

    at2 = AppTest.from_file(APP_PATH, default_timeout=20)
    at2.run()
    assert len(at2.exception) == 0

    # Open first person card
    open_btns = [b for b in at2.button if b.label == "Open"]
    assert len(open_btns) == 2
    open_btns[0].click().run()
    assert len(at2.exception) == 0

    assert len([b for b in at2.button if b.label == "Delete"]) == 1

    # Two-step Reset App -> Confirm Delete wipes all photos and resets cleanly
    at2.button(key="nav_reset").click().run()
    assert len(at2.exception) == 0
    at2.button(key="confirm_reset_yes").click().run()
    assert len(at2.exception) == 0
    assert at2.session_state["active_tab"] == "People"
    assert vault.get_storage_stats().photo_count == 0
