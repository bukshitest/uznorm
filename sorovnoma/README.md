# Soʻrovnoma: talaba va oʻqituvchilardan qidiruv soʻrovlarini yigʻish

Sahifa GitHub Pages’da turadi, javoblar Google Jadvalga yoziladi. Har bir soʻrov alohida qator boʻladi.

## 1. Google Jadval ochish
1. drive.google.com → Yangi → Google Jadvallar. Nomi: `Soʻrovnoma javoblari`.
2. Jadvalni faqat oʻzingiz koʻrasiz; ruxsat berish shart emas.

## 2. Javoblarni qabul qiladigan skript
1. Jadvalda: Kengaytmalar → Apps Script.
2. Ochilgan oynadagi kodni oʻchirib, `apps_script.gs` faylining matnini qoʻying, saqlang.
3. Joylashtirish (Deploy) → Yangi joylashtirish → turi: **Veb-ilova**.
   - Kim nomidan ishga tushadi: **Men**
   - Kimga ruxsat: **Hamma** (javob yuboradiganlar Google hisobisiz yubora olishi uchun)
4. Joylashtirish → ruxsat soʻralsa, oʻz hisobingizni tanlab ruxsat bering.
5. Berilgan manzilni (`https://script.google.com/macros/s/.../exec`) nusxalang.

## 3. Sahifani sozlash
`index.html` ning pastidagi `CONFIG` qismida:
```js
ENDPOINT: "https://script.google.com/macros/s/.../exec",
FANLAR: ["Dasturlash asoslari", "Maʼlumotlar bazasi"]   // hujjatlari yigʻilgan fanlar
```

## 4. GitHub Pages yoqish
Repo → Settings → Pages → Source: `Deploy from a branch`, branch `main`, papka `/ (root)` → Save.
Bir-ikki daqiqadan keyin sahifa manzili: `https://bukshitest.github.io/uznorm/sorovnoma/`.
Shu havolani (yoki QR kodini) guruhlarga yuboring.

## 5. Statistikani kuzatish
`apps_script.gs` dagi `KALIT` qiymatini oʻzingiz oʻylab topgan soʻzga almashtiring va qayta joylashtiring
(Joylashtirish → Joylashtirishlarni boshqarish → tahrirlash → Yangi versiya).
`natijalar.html` dagi `ENDPOINT` ga oʻsha manzilni yozing. Sahifa: `https://bukshitest.github.io/uznorm/sorovnoma/natijalar.html`.
U yerda jami soʻrovlar, ishtirokchilar, kirill ulushi, fanlar boʻyicha son (kamida 5 ta), talaba/oʻqituvchi va kunlar koʻrinadi.
Soʻrovlar matni faqat kalit kiritilganda chiqadi. Sinov koʻrinishi: manzil oxiriga `?demo` qoʻshing.

## 6. Javoblarni olish
Google Jadval → Fayl → Yuklab olish → Microsoft Excel (.xlsx). Keyin:
```
python tools/sorovnoma_jadvalga.py "Soʻrovnoma javoblari.xlsx"
```
Natija `Sorovlar_jadvali.xlsx` — baholash vositasi (`tools/qidiruv_baholash.py`) shu faylni oʻqiydi.
`Turi` ustunini (kalit soʻzlar / savol) tekshirib chiqing: skript faqat `?` bilan tugaganlarni savol deb belgilaydi.

Eslatma: soʻrov matni hech qayerda tuzatilmaydi — apostrof, imlo, katta-kichik harf shundayligicha saqlanadi.
Ism-sharif yigʻilmaydi.
