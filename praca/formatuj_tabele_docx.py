#!/usr/bin/env python3
"""Lekki post-processing tabel w wygenerowanym pliku DOCX (bez zależności zewnętrznych).

Dostosowuje czytelność tabel wygenerowanych przez Pandoc:
- zmniejsza czcionkę w szerokich tabelach (8 pt dla >=9 kolumn, 9 pt dla pozostałych),
- dodaje delikatne poziome obramowania i marginesy wewnętrzne komórek,
- zapobiega łamaniu pojedynczych wierszy między stronami (w:cantSplit),
- wymusza powtarzanie nagłówka tabeli na kolejnych stronach (w:tblHeader).
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
ET.register_namespace("w", W_NS)


def _w(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def _set_borders(tbl_pr: ET.Element) -> None:
    old = tbl_pr.find(_w("tblBorders"))
    if old is not None:
        tbl_pr.remove(old)
    borders = ET.SubElement(tbl_pr, _w("tblBorders"))
    spec = {
        "top": ("single", "8", "334155"),
        "bottom": ("single", "8", "334155"),
        "insideH": ("single", "4", "CBD5E1"),
        "left": ("none", "0", "auto"),
        "right": ("none", "0", "auto"),
        "insideV": ("none", "0", "auto"),
    }
    for side, (val, sz, color) in spec.items():
        ET.SubElement(
            borders,
            _w(side),
            {_w("val"): val, _w("sz"): sz, _w("space"): "0", _w("color"): color},
        )


def _set_cell_margins(tbl_pr: ET.Element, top: int = 60, bottom: int = 60, left: int = 70, right: int = 70) -> None:
    old = tbl_pr.find(_w("tblCellMar"))
    if old is not None:
        tbl_pr.remove(old)
    mar = ET.SubElement(tbl_pr, _w("tblCellMar"))
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        ET.SubElement(mar, _w(side), {_w("w"): str(val), _w("type"): "dxa"})


def _set_run_font_size(run: ET.Element, half_points: int) -> None:
    r_pr = run.find(_w("rPr"))
    if r_pr is None:
        r_pr = ET.Element(_w("rPr"))
        run.insert(0, r_pr)
    for tag in ("sz", "szCs"):
        el = r_pr.find(_w(tag))
        if el is None:
            el = ET.SubElement(r_pr, _w(tag))
        el.set(_w("val"), str(half_points))


def _style_table(tbl: ET.Element) -> None:
    rows = tbl.findall(_w("tr"))
    if not rows:
        return

    grid = tbl.find(_w("tblGrid"))
    n_cols = len(grid.findall(_w("gridCol"))) if grid is not None else len(rows[0].findall(_w("tc")))

    # 8 pt (16 half-points) dla bardzo szerokich tabel (>= 9 kolumn), 9 pt (18) dla pozostałych
    if n_cols >= 9:
        font_hp = 16
        pad_lr = 45
    else:
        font_hp = 18
        pad_lr = 70

    tbl_pr = tbl.find(_w("tblPr"))
    if tbl_pr is None:
        tbl_pr = ET.Element(_w("tblPr"))
        tbl.insert(0, tbl_pr)

    # Pełna szerokość tabeli względem strony
    tbl_w = tbl_pr.find(_w("tblW"))
    if tbl_w is None:
        tbl_w = ET.SubElement(tbl_pr, _w("tblW"))
    tbl_w.set(_w("w"), "5000")
    tbl_w.set(_w("type"), "pct")

    _set_borders(tbl_pr)
    _set_cell_margins(tbl_pr, top=55, bottom=55, left=pad_lr, right=pad_lr)

    for row_idx, tr in enumerate(rows):
        tr_pr = tr.find(_w("trPr"))
        if tr_pr is None:
            tr_pr = ET.Element(_w("trPr"))
            tr.insert(0, tr_pr)
        if tr_pr.find(_w("cantSplit")) is None:
            ET.SubElement(tr_pr, _w("cantSplit"))
        if row_idx == 0 and tr_pr.find(_w("tblHeader")) is None:
            ET.SubElement(tr_pr, _w("tblHeader"))

        for tc in tr.findall(_w("tc")):
            if row_idx == 0:
                tc_pr = tc.find(_w("tcPr"))
                if tc_pr is None:
                    tc_pr = ET.Element(_w("tcPr"))
                    tc.insert(0, tc_pr)
                old_shd = tc_pr.find(_w("shd"))
                if old_shd is not None:
                    tc_pr.remove(old_shd)
                ET.SubElement(
                    tc_pr,
                    _w("shd"),
                    {_w("val"): "clear", _w("color"): "auto", _w("fill"): "F1F5F9"},
                )

            for p in tc.findall(_w("p")):
                p_pr = p.find(_w("pPr"))
                if p_pr is None:
                    p_pr = ET.Element(_w("pPr"))
                    p.insert(0, p_pr)
                spacing = p_pr.find(_w("spacing"))
                if spacing is None:
                    spacing = ET.SubElement(p_pr, _w("spacing"))
                spacing.set(_w("before"), "0")
                spacing.set(_w("after"), "0")
                spacing.set(_w("line"), "240")
                spacing.set(_w("lineRule"), "auto")

                for r in p.findall(_w("r")):
                    _set_run_font_size(r, font_hp)
                    if row_idx == 0:
                        r_pr = r.find(_w("rPr"))
                        if r_pr.find(_w("b")) is None:
                            ET.SubElement(r_pr, _w("b"))


def _make_page_break() -> ET.Element:
    p = ET.Element(_w("p"))
    r = ET.SubElement(p, _w("r"))
    ET.SubElement(r, _w("br"), {_w("type"): "page"})
    return p


def _move_toc_after_abstract(root: ET.Element) -> bool:
    """Przenosi blok spisu treści (w:sdt) za Streszczenie, tuż przed '1. Wstęp'."""
    body = root.find(_w("body"))
    if body is None:
        return False

    children = list(body)
    toc_el = None
    for el in children:
        if el.tag == _w("sdt"):
            txt = "".join(t.text or "" for t in el.iter(_w("t")))
            if "Spis treści" in txt or "Table of Contents" in txt:
                toc_el = el
                break
    if toc_el is None:
        return False

    insert_idx = None
    for idx, el in enumerate(children):
        if el.tag == _w("p"):
            txt = "".join(t.text or "" for t in el.iter(_w("t"))).strip()
            if txt.startswith("1. Wstęp"):
                insert_idx = idx
                # Cofnij przed sąsiadujący bookmarkStart, aby nie rozdzielić zakładki od nagłówka
                while insert_idx > 0 and children[insert_idx - 1].tag == _w("bookmarkStart"):
                    insert_idx -= 1
                break
    if insert_idx is None:
        return False

    body.remove(toc_el)
    # Po usunięciu toc_el (indeks 0 lub inny sprzed insert_idx) skoryguj pozycję
    new_children = list(body)
    target = children[insert_idx]
    target_idx = new_children.index(target)
    body.insert(target_idx, toc_el)
    body.insert(target_idx + 1, _make_page_break())
    return True


def _add_space_after_tables(root: ET.Element, space_before_dxa: int = 200) -> int:
    """Dodaje czytelny odstęp (domyślnie 10 pt) przed akapitem następującym po każdej tabeli."""
    body = root.find(_w("body"))
    if body is None:
        return 0
    children = list(body)
    updated = 0
    for idx, el in enumerate(children[:-1]):
        if el.tag != _w("tbl"):
            continue
        nxt = children[idx + 1]
        if nxt.tag != _w("p"):
            continue
        p_pr = nxt.find(_w("pPr"))
        if p_pr is None:
            p_pr = ET.Element(_w("pPr"))
            nxt.insert(0, p_pr)
        spacing = p_pr.find(_w("spacing"))
        if spacing is None:
            spacing = ET.SubElement(p_pr, _w("spacing"))
        try:
            current = int(spacing.get(_w("before"), "0"))
        except ValueError:
            current = 0
        if current < space_before_dxa:
            spacing.set(_w("before"), str(space_before_dxa))
            updated += 1
    return updated


def _ensure_unlisted_heading_styles(styles_root: ET.Element) -> None:
    """Dodaje style UnlistedHeading1..3 dziedziczące wygląd z Heading1..3, lecz wykluczone ze spisu treści (outlineLvl=9)."""
    existing = {st.get(_w("styleId")) for st in styles_root.findall(_w("style"))}
    for lvl in (1, 2, 3):
        sid = f"UnlistedHeading{lvl}"
        if sid in existing:
            continue
        st = ET.SubElement(
            styles_root,
            _w("style"),
            {_w("type"): "paragraph", _w("styleId"): sid, _w("customStyle"): "1"},
        )
        ET.SubElement(st, _w("name"), {_w("val"): f"Unlisted Heading {lvl}"})
        ET.SubElement(st, _w("basedOn"), {_w("val"): f"Heading{lvl}"})
        ET.SubElement(st, _w("next"), {_w("val"): "BodyText"})
        p_pr = ET.SubElement(st, _w("pPr"))
        ET.SubElement(p_pr, _w("outlineLvl"), {_w("val"): "9"})


def _exclude_frontmatter_from_toc(root: ET.Element) -> int:
    """Zamienia style Heading1..3 przed '1. Wstęp' (strona tytułowa, Streszczenie) na UnlistedHeading1..3."""
    body = root.find(_w("body"))
    if body is None:
        return 0
    mapping = {
        "Heading1": "UnlistedHeading1",
        "Heading2": "UnlistedHeading2",
        "Heading3": "UnlistedHeading3",
    }
    changed = 0
    for el in list(body):
        if el.tag != _w("p"):
            continue
        txt = "".join(t.text or "" for t in el.iter(_w("t"))).strip()
        if txt.startswith("1. Wstęp"):
            break
        p_pr = el.find(_w("pPr"))
        if p_pr is None:
            continue
        p_style = p_pr.find(_w("pStyle"))
        if p_style is not None:
            val = p_style.get(_w("val"), "")
            if val in mapping:
                p_style.set(_w("val"), mapping[val])
                outline = p_pr.find(_w("outlineLvl"))
                if outline is None:
                    outline = ET.SubElement(p_pr, _w("outlineLvl"))
                outline.set(_w("val"), "9")
                changed += 1
    return changed


def process_docx(docx_path: Path) -> tuple[int, bool, int]:
    with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    table_count = 0
    toc_moved = False
    unlisted_count = 0
    try:
        with zipfile.ZipFile(docx_path, "r") as zin, zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "word/styles.xml":
                    styles_root = ET.fromstring(data)
                    _ensure_unlisted_heading_styles(styles_root)
                    data = ET.tostring(styles_root, encoding="utf-8", xml_declaration=True)
                elif item.filename == "word/document.xml":
                    root = ET.fromstring(data)
                    for tbl in root.iter(_w("tbl")):
                        _style_table(tbl)
                        table_count += 1
                    _add_space_after_tables(root)
                    unlisted_count = _exclude_frontmatter_from_toc(root)
                    toc_moved = _move_toc_after_abstract(root)
                    data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
                zout.writestr(item, data)
        shutil.move(str(tmp_path), str(docx_path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return table_count, toc_moved, unlisted_count


def main() -> None:
    if len(sys.argv) != 2:
        print("Użycie: python3 formatuj_tabele_docx.py <sciezka_do_docx>", file=sys.stderr)
        sys.exit(2)
    path = Path(sys.argv[1])
    if not path.exists():
        print(f"Nie znaleziono pliku: {path}", file=sys.stderr)
        sys.exit(1)
    count, toc_moved, unlisted_count = process_docx(path)
    toc_msg = " przeniesiono spis treści za Streszczenie." if toc_moved else ""
    unlisted_msg = f" wykluczono ze spisu treści: {unlisted_count} nagłówków wstępnych." if unlisted_count else ""
    print(f"--> Sformatowano tabele w {path.name}: {count} tabel.{toc_msg}{unlisted_msg}")


if __name__ == "__main__":
    main()
