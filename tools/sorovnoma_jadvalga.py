# -*- coding: utf-8 -*-
"""Google Jadvaldan yuklab olingan soʻrovnoma javoblarini (Javoblar.xlsx yoki .csv)
Sorovlar_jadvali.xlsx shakliga oʻtkazadi: ID, Soʻrov matni, Yozuv, Turi, Fan, Kim yozdi, Kurs, Izoh.
Soʻrov matni oʻzgartirilmaydi; boʻsh va aynan takroriy qatorlar tashlanadi.
Ishlatish: python tools/sorovnoma_jadvalga.py Javoblar.xlsx [Sorovlar_jadvali.xlsx]"""
import sys, csv
from openpyxl import Workbook, load_workbook

def rows_of(path):
    if path.lower().endswith('.csv'):
        with open(path, encoding='utf-8-sig') as f:
            r = list(csv.reader(f))
    else:
        r = [list(x) for x in load_workbook(path, data_only=True).worksheets[0].iter_rows(values_only=True)]
    head = [str(h or '').strip() for h in r[0]]
    return [dict(zip(head, x)) for x in r[1:]]

def main(src, out='Sorovlar_jadvali.xlsx'):
    seen, data = set(), []
    for d in rows_of(src):
        t = str(d.get('Soʻrov') or '').lstrip("'")
        if not t.strip(): continue
        key = (d.get('Sessiya'), t)
        if key in seen: continue
        seen.add(key); data.append(d | {'Soʻrov': t})
    wb = Workbook(); ws = wb.active; ws.title = 'Soʻrovlar'
    ws.append(['ID', 'Soʻrov matni (qanday yozilgan boʻlsa, shundayligicha)', 'Yozuv', 'Turi', 'Fan', 'Kim yozdi', 'Kurs', 'Izoh'])
    yoz = {'lotin': 'lotin (1995)', 'kirill': 'kirill', 'yangi lotin (2026)': 'yangi lotin (2026)', 'aralash': 'aralash'}
    for i, d in enumerate(data, 1):
        t = d['Soʻrov']; turi = 'savol' if t.rstrip().endswith('?') else ''
        ws.append([f'Q{i:03d}', t, yoz.get(str(d.get('Yozuv (avtomatik)') or ''), ''), turi, d.get('Fan'), d.get('Kim'), d.get('Kurs'), f"sessiya {d.get('Sessiya')}"])
    wb.save(out); print(f'{len(data)} ta soʻrov -> {out}')

if __name__ == '__main__':
    main(*sys.argv[1:])
