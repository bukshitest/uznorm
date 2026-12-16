# -*- coding: utf-8 -*-
"""
Yigʻilgan soʻrovlar jadvalini tekshirish (4-maqola uchun).

Ishlatish:
    python tools/sorovlar_tekshirish.py  Sorovlar_jadvali.xlsx

Tekshiriladi: boʻsh va takroriy soʻrovlar (yozuvdan qatʼi nazar — uznorm kanonik shakli boʻyicha),
belgilangan yozuv bilan haqiqiy yozuvning mosligi, soʻrov uzunligi, turlar, fanlar va yozuvlar taqsimoti.
Natija ekranga chiqadi va sorovlar_hisobot.json fayliga yoziladi.
"""
import os, sys, json, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import uznorm as Z
from openpyxl import load_workbook

MAP = {"Kir": "kirill", "L95": "lotin (1995)", "L95?": "lotin (1995)", "L26": "yangi lotin (2026)"}


def detect(text):
    """Faqat yozuvni koʻrsatadigan tokenlar hisobga olinadi: kirill harfli, ö ğ ş ç li yoki oʻ, gʻ, sh, ch li.
    Ikkala lotinda bir xil yoziladigan tokenlar (kitob, uslubiy) neytral."""
    toks = Z.TOKEN.findall(Z.U(text)); z = collections.Counter()
    for t in toks:
        s = Z.script(t)
        if s == "Kir": z["kirill"] += 1
        elif s == "L26": z["yangi lotin (2026)"] += 1
        elif s in ("L95", "L95?") and (s == "L95?" or any(ch in Z.APOS for ch in t)):
            z["lotin (1995)"] += 1
    if not z: return "lotin (1995)" if toks else None
    if len(z) > 1 and min(z.values()) / sum(z.values()) >= 0.2: return "aralash"
    return z.most_common(1)[0][0]


def main(path):
    ws = load_workbook(path, data_only=True)["Soʻrovlar"]
    rows = [r for r in ws.iter_rows(min_row=2, values_only=True) if r and r[1] and str(r[1]).strip()]
    seen, dup, mism, out = {}, [], [], []
    for r in rows:
        qid, text = r[0], str(r[1]).strip()
        key = " ".join(Z.normalize(text)).replace(Z.TUTUQ, "")
        if key in seen: dup.append((qid, seen[key], text))
        else: seen[key] = qid
        d = detect(text)
        if r[2] and d and d != r[2]: mism.append((qid, text, r[2], d))
        out.append({"id": qid, "text": text, "yozuv": r[2] or d, "aniqlangan_yozuv": d, "turi": r[3], "fan": r[4],
                    "kim": r[5], "kurs": r[6], "soʻzlar": len(text.split())})
    words = [o["soʻzlar"] for o in out]
    R = {"soʻrovlar": len(out), "takroriylar": len(dup), "yozuv_mos_emas": len(mism),
         "oʻrtacha_uzunlik_soʻz": round(sum(words) / len(words), 1) if words else 0,
         "yozuvlar": dict(collections.Counter(o["yozuv"] for o in out)),
         "turlar": dict(collections.Counter(o["turi"] for o in out)),
         "fanlar": dict(collections.Counter(o["fan"] for o in out)),
         "kim_yozdi": dict(collections.Counter(o["kim"] for o in out)),
         "takroriy_roʻyxat": dup, "yozuvi_mos_emas_roʻyxat": mism}
    json.dump({"hisobot": R, "soʻrovlar": out}, open("sorovlar_hisobot.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"Soʻrovlar: {R['soʻrovlar']}  |  takroriy: {R['takroriylar']}  |  yozuvi mos emas: {R['yozuv_mos_emas']}")
    print("Yozuvlar:", R["yozuvlar"]); print("Turlar:", R["turlar"]); print("Fanlar:", R["fanlar"])
    print("Oʻrtacha uzunlik:", R["oʻrtacha_uzunlik_soʻz"], "soʻz")
    for q, first, t in dup: print(f"  takroriy: {q} = {first}: {t}")
    for q, t, a, b in mism: print(f"  yozuv: {q}: «{t}» — jadvalda «{a}», aniqlandi «{b}»")
    if R["soʻrovlar"] < 50: print("Diqqat: kamida 50 ta soʻrov tavsiya etiladi.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    main(sys.argv[1])
