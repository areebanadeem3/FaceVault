"""FaceVault — Minimalist 4-color Streamlit interface."""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path
from typing import Callable

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from PIL import Image, ImageOps

from src.pretrained_models.insightface_models import download_models, models_ready
from src.settings import DEFAULT_VAULT_DIR, PipelineConfig
from src.sorting_pipeline.photo_processor import FacePipeline
from src.sorting_pipeline.pointer_vault import VaultManager

NAV_TABS = ("People", "Ingest")
IMAGE_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]
STYLES_PATH = ROOT_DIR / "styles.css"


def _fmt_bytes(num_bytes: int) -> str:
    val = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB"):
        if val < 1024.0:
            return f"{val:.0f} B" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{val:.1f} GB"


def _fit_rgb(path: str, size: tuple[int, int]) -> Image.Image:
    with Image.open(path) as img:
        return ImageOps.fit(ImageOps.exif_transpose(img).convert("RGB"), size, Image.Resampling.LANCZOS)


def _pad_rgb(path: str, size: tuple[int, int]) -> Image.Image:
    """Whole photo, letterboxed into a fixed frame so cards line up without cropping."""
    with Image.open(path) as img:
        return ImageOps.pad(ImageOps.exif_transpose(img).convert("RGB"), size, Image.Resampling.LANCZOS, color=(243, 236, 225))


def _view_photo(path: str, name: str) -> None:
    """Full-screen viewer (a dialog stretched to the window by styles.css); X closes it."""
    def _body() -> None:
        with Image.open(path) as img:
            st.image(ImageOps.exif_transpose(img).convert("RGB"), width="stretch")
    st.dialog(name, width="large")(_body)()


def _html(markup: str, target=st) -> None:
    target.markdown(markup, unsafe_allow_html=True)


def _div(cls: str, text: str, tooltip: bool = False) -> str:
    esc = html.escape(text)
    return f'<div class="{cls}" title="{esc}">{esc}</div>' if tooltip else f'<div class="{cls}">{esc}</div>'


def _notice(text: str, emphasis: bool = False) -> None:
    _html(_div("fv-notice fv-notice-strong" if emphasis else "fv-notice", text))


def _back_button(key: str) -> None:
    if st.button("Back", key=key, width="stretch"):
        st.session_state["selected_view"] = None
        st.rerun()


def _photo_grid(vault: VaultManager, photos: list[dict], caption: Callable[[dict], str], key_prefix: str) -> None:
    """Four-column grid of whole-photo cards, each with View (full size) and Delete buttons."""
    cols = st.columns(4)
    for i, ph in enumerate(photos):
        with cols[i % 4], st.container(border=True):
            st.image(_pad_rgb(ph["path"], (480, 360)), width="stretch")
            _html(_div("fv-filename", ph["orig_name"], True) + _div("fv-meta", caption(ph), True))
            b1, b2 = st.columns(2)
            if b1.button("View", key=f"view_{key_prefix}_{ph['id']}", width="stretch"):
                _view_photo(ph["path"], ph["orig_name"])
            if b2.button("Delete", key=f"del_{key_prefix}_{ph['id']}", width="stretch"):
                vault.delete_photo(ph["id"])
                st.rerun()


@st.cache_resource(show_spinner=False)
def _load_pipeline() -> FacePipeline:
    return FacePipeline(config=PipelineConfig())


def _get_vault() -> VaultManager:
    env_dir = os.environ.get("FACEVAULT_DIR")
    return VaultManager(Path(env_dir).expanduser() if env_dir else DEFAULT_VAULT_DIR)


def _render_header(vault: VaultManager) -> int:
    s = vault.get_storage_stats()
    saved = f"{_fmt_bytes(s.saved_bytes)} ({s.savings_pct:.0f}%)" if s.saved_bytes > 0 else "0 B"
    items = [("Photos", str(s.photo_count)), ("People", str(s.people_count)), ("Pointers", str(s.total_pointers)), ("Saved", saved)]
    stats_html = "".join(
        f'<div class="fv-stat"><span class="fv-stat-val">{v}</span><span class="fv-stat-lbl">{k}</span></div>'
        for k, v in items
    )
    _html(f'<div class="fv-header"><div class="fv-brand">FaceVault</div><div class="fv-stats">{stats_html}</div></div>')
    return s.photo_count


def _render_nav(vault: VaultManager, photo_count: int) -> str:
    active = st.session_state.get("active_tab", "People")
    if active not in NAV_TABS:
        active = "People"
    cols = st.columns([1, 1, 1, 3.8, 1.2], gap="small")
    for idx, name in enumerate(NAV_TABS):
        with cols[idx]:
            if st.button(name, key=f"nav_{name}", type="primary" if active == name else "secondary", width="stretch"):
                if name == "People" and active == "People":
                    st.session_state["selected_view"] = None
                st.session_state["active_tab"] = name
                st.session_state["confirm_reset"] = False
                st.rerun()
    with cols[4]:
        if st.button("Reset App", key="nav_reset", disabled=(photo_count == 0), width="stretch"):
            st.session_state["confirm_reset"] = not st.session_state.get("confirm_reset", False)
            st.rerun()
    _html('<div class="fv-nav-rule"></div>')

    if st.session_state.get("confirm_reset") and photo_count > 0:
        with st.container(border=True):
            c_msg, c_yes, c_no = st.columns([4.4, 1.3, 1.0], vertical_alignment="center")
            c_msg.markdown(f"**Delete all {photo_count} photo(s) and reset the app?**")
            if c_yes.button("Confirm Delete", key="confirm_reset_yes", type="primary", width="stretch"):
                vault.clear_vault()
                for k in ("selected_view", "last_ingest", "confirm_reset"):
                    st.session_state[k] = None
                st.session_state["active_tab"] = "People"
                st.session_state["uploader_gen"] = st.session_state.get("uploader_gen", 0) + 1
                st.rerun()
            if c_no.button("Cancel", key="confirm_reset_no", width="stretch"):
                st.session_state["confirm_reset"] = False
                st.rerun()
    return active


def _render_people(vault: VaultManager) -> None:
    people, unsorted = vault.list_people(), vault.get_unsorted_photos()
    sel = st.session_state.get("selected_view")
    if (isinstance(sel, int) and not any(p["id"] == sel for p in people)) or (sel == "unsorted" and not unsorted):
        st.session_state["selected_view"] = sel = None

    if sel == "unsorted":
        c1, c2 = st.columns([1, 7], vertical_alignment="center")
        with c1:
            _back_button("back_unsorted")
        c2.markdown(f"**Unsorted** · {len(unsorted)} photo(s)")
        _photo_grid(
            vault,
            unsorted,
            lambda ph: "No faces detected" if ph["total_faces"] == 0 else f"{ph['total_faces']} unmatched face(s)",
            "insp_u",
        )
        return

    if isinstance(sel, int):
        person = next(p for p in people if p["id"] == sel)
        photos = vault.get_person_photos(sel)

        c1, c2 = st.columns([1, 7], vertical_alignment="center")
        with c1:
            _back_button("back_person")
        c2.markdown(f"**{html.escape(person['name'])}** · {len(photos)} photo(s)")

        def _co_people(ph: dict) -> str:
            co = [n for n in ph["people_names"] if n != person["name"]]
            return f"Group ({ph['linked_people_count']}): {', '.join(co)}" if co else "Solo"

        _photo_grid(vault, photos, _co_people, f"insp_p_{sel}")
        return

    if not people and not unsorted:
        _notice("No photos indexed. Add images in Ingest.")
        return

    cols = st.columns(5)
    for i, person in enumerate(people):
        with cols[i % 5], st.container(border=True):
            if person["cover_thumb"]:
                st.image(person["cover_thumb"], width="stretch")
            _html(_div("fv-filename", person["name"]) + _div("fv-meta", f"{person['photo_count']} photo(s)"))
            if st.button("Open", key=f"open_person_{person['id']}", width="stretch"):
                st.session_state["selected_view"] = person["id"]
                st.rerun()
    if unsorted:
        with cols[len(people) % 5], st.container(border=True):
            st.image(_fit_rgb(unsorted[0]["path"], (224, 224)), width="stretch")
            _html(_div("fv-filename", "Unsorted") + _div("fv-meta", f"{len(unsorted)} photo(s)"))
            if st.button("Open", key="open_unsorted", width="stretch"):
                st.session_state["selected_view"] = "unsorted"
                st.rerun()


def _run_ingest(action: Callable[[FacePipeline, Callable[[int, int, str], None]], object]) -> None:
    bar, status = st.progress(0.0), st.empty()
    _html(_div("fv-meta", "Loading models..."), status)
    pipe = _load_pipeline()

    def _cb(done: int, total: int, label: str) -> None:
        bar.progress(min(1.0, done / max(1, total)))
        _html(_div("fv-meta", f"{done}/{total} · {label}"), status)

    st.session_state["last_ingest"] = action(pipe, _cb)
    bar.progress(1.0)


def _render_ingest(vault: VaultManager) -> None:
    gen = st.session_state.get("uploader_gen", 0)
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(border=True):
        _html(_div("fv-label", "Upload Photos"))
        uploaded = st.file_uploader("Images", type=IMAGE_TYPES, accept_multiple_files=True, key=f"up_{gen}", label_visibility="collapsed")
        run_up = st.button("Process Upload", type="primary", disabled=not uploaded, width="stretch")
    with c2, st.container(border=True):
        _html(_div("fv-label", "Import Folder"))
        folder_files = st.file_uploader("Folder", type=IMAGE_TYPES, accept_multiple_files="directory", key=f"dir_{gen}", label_visibility="collapsed")
        run_dir = st.button("Import Folder", type="primary", disabled=not folder_files, width="stretch")

    files = uploaded if run_up else folder_files if run_dir else None
    if files:
        items = [(Path(f.name).name, f.getvalue()) for f in sorted(files, key=lambda f: f.name)]
        _run_ingest(lambda p, cb: vault.ingest_items(items, p, progress_callback=cb))
        st.session_state["uploader_gen"] = gen + 1
        st.rerun()

    s = st.session_state.get("last_ingest")
    if s is not None:
        msg = f"Added {s.added_photos} photo(s) · {s.faces_detected} face(s) · {s.matched_existing_faces} matched · {s.new_people_created} new people"
        if s.skipped_duplicates:
            msg += f" · {s.skipped_duplicates} duplicate(s) skipped"
        _notice(msg)
        if s.failed_files:
            _notice("Failed: " + ", ".join(s.failed_files[:5]), emphasis=True)


def _ensure_models() -> None:
    """First run only: show a download screen until the face models are on disk."""
    if models_ready():
        return
    _html('<div class="fv-header"><div class="fv-brand">FaceVault</div></div>')
    _notice("First run: downloading the face models (about 175 MB). This happens only once.", emphasis=True)
    bar, status = st.progress(0.0), st.empty()

    def _cb(done: int, total: int) -> None:
        if total:
            bar.progress(min(1.0, done / total))
        _html(_div("fv-meta", f"{_fmt_bytes(done)} / {_fmt_bytes(total) if total else '?'}"), status)

    try:
        download_models(_cb)
    except Exception as exc:  # network errors, interrupted downloads
        st.error(f"Model download failed: {exc}. Check your internet connection and reload the page.")
        st.stop()
    st.rerun()


def main() -> None:
    st.set_page_config(page_title="FaceVault", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(f"<style>{STYLES_PATH.read_text()}</style>", unsafe_allow_html=True)
    _ensure_models()
    vault = _get_vault()
    photo_count = _render_header(vault)
    tab = _render_nav(vault, photo_count)
    {"People": _render_people, "Ingest": _render_ingest}[tab](vault)


if __name__ == "__main__":
    main()
