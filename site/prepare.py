#!/usr/bin/env python3
"""Run by Quarto before each render: the two PDFs of the book go into the site."""
import pathlib
import shutil

site = pathlib.Path(__file__).resolve().parent
(site / "files").mkdir(exist_ok=True)
for source, name in (("book.pdf", "yolah-book.pdf"), ("book-fr.pdf", "yolah-livre.pdf")):
    shutil.copy2(site.parent / "book" / source, site / "files" / name)
