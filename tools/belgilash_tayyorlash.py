# -*- coding: utf-8 -*-
"""
Real hujjatlarni belgilash uchun Excel jadval tayyorlash.

Ishlatish:
    python tools/belgilash_tayyorlash.py  <hujjatlar_papkasi>  [natija.xlsx]

Papkadagi barcha .docx va .pdf fayllar oʻqiladi. Sarlavha boʻlishi mumkin boʻlgan barcha qisqa
bloklar (25 soʻzgacha, kod emas) jadvalga yoziladi. Belgilovchi «Daraja» ustuniga raqam qoʻyadi:
    0 — sarlavha emas, 1 — eng yuqori daraja (hujjat nomi yoki bob), 2, 3, 4 — quyi darajalar.
Algoritm natijasi jadvalda koʻrsatilmaydi: belgilash mustaqil boʻlishi kerak.
"""
import os, sys, glob, hashlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import uzstruct as S
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation

MAXW = 25


def file_hash(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()[:10]


def main(folder, out):
    files = sorted(glob.glob(os.path.join(folder, "**", "*.docx"), recursive=True) +
                   glob.glob(os.path.join(folder, "**", "*.pdf"), recursive=True))
    files = [f for f in files if not os.path.basename(f).startswith("~$")]
    wb = Workbook(); ws = wb.active; ws.title = "Belgilash"
    head = ["Fayl", "Blok №", "Matn", "Soʻzlar", "Daraja (0–4)", "Izoh"]
    ws.append(head)
    hfill = PatternFill("solid", fgColor="D9D9D9"); thin = Side(style="thin", color="BFBFBF")
    for c in ws[1]:
        c.font = Font(bold=True); c.fill = hfill; c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    info = wb.create_sheet("Fayllar"); info.append(["Fayl", "Format", "Bloklar", "Jadvaldagi bloklar", "Nazorat kodi"])
    for c in info[1]: c.font = Font(bold=True); c.fill = hfill
    skipped = []
    for f in files:
        rel = os.path.relpath(f, folder)
        try:
            blocks = S.parse_pdf(f) if f.lower().endswith(".pdf") else S.parse_docx(f)
        except Exception as e:
            skipped.append((rel, str(e)[:60])); continue
        if len(blocks) < 5:
            skipped.append((rel, "matn qatlami yoʻq yoki juda qisqa (skanerlangan boʻlishi mumkin)")); continue
        n = 0
        for i, b in enumerate(blocks):
            w = len(b["text"].split())
            if w > MAXW or b["mono"] >= .5: continue
            ws.append([rel, i, b["text"][:300], w, None, None]); n += 1
        info.append([rel, f.rsplit(".", 1)[-1].upper(), len(blocks), n, file_hash(f)])
    dv = DataValidation(type="whole", operator="between", formula1="0", formula2="4", allow_blank=True,
                        showErrorMessage=True, errorTitle="Notoʻgʻri qiymat", error="0, 1, 2, 3 yoki 4 kiriting")
    ws.add_data_validation(dv); dv.add(f"E2:E{ws.max_row}")
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(vertical="top", wrap_text=(c.column == 3)); c.border = Border(bottom=thin)
        row[4].fill = PatternFill("solid", fgColor="FFF2CC")
    for col, w in zip("ABCDEF", [28, 8, 80, 8, 12, 25]): ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"; ws.auto_filter.ref = f"A1:F{ws.max_row}"
    for col, w in zip("ABCDE", [40, 8, 10, 18, 14]): info.column_dimensions[col].width = w
    if skipped:
        sk = wb.create_sheet("Oʻqilmagan"); sk.append(["Fayl", "Sabab"])
        for r in skipped: sk.append(list(r))
    wb.save(out)
    print(f"{len(files)} fayl, {ws.max_row - 1} qator belgilash uchun → {out}")
    if skipped: print(f"Oʻqilmagan fayllar: {len(skipped)} (jadvaldagi «Oʻqilmagan» varagʻiga qarang)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "belgilash.xlsx")
