// Google Apps Script: soʻrovnoma javoblarini Google Jadvalga yozadi.
// Oʻrnatish: README.md, 2-qadam.
const SHEET = 'Javoblar';

function doPost(e) {
  const lock = LockService.getScriptLock();
  lock.waitLock(10000);
  try {
    const ss = SpreadsheetApp.getActiveSpreadsheet();
    let sh = ss.getSheetByName(SHEET);
    if (!sh) {
      sh = ss.insertSheet(SHEET);
      sh.appendRow(['Vaqt', 'Sessiya', 'Kim', 'Fan', 'Kurs', 'Tartib', 'Soʻrov', 'Yozuv (avtomatik)']);
      sh.setFrozenRows(1);
    }
    const data = JSON.parse(e.postData.contents);
    const rows = (data.rows || []).slice(0, 5).map(r => [
      r.vaqt, r.sessiya, r.rol, String(r.fan).slice(0, 120), r.kurs, r.tartib,
      "'" + String(r.sorov).slice(0, 300),   // ' — matn formula sifatida oʻqilmasligi uchun
      r.yozuv
    ]);
    if (rows.length) sh.getRange(sh.getLastRow() + 1, 1, rows.length, rows[0].length).setValues(rows);
    return ContentService.createTextOutput('ok');
  } finally {
    lock.releaseLock();
  }
}

// Statistika sahifasi (natijalar.html) uchun. Kalitni oʻzingiz oʻylab topib yozing:
// kalit bilan soʻrovlar matni ham koʻrinadi, kalitsiz faqat sonlar.
const KALIT = 'bu-yerga-maxfiy-soz';

function doGet(e) {
  const sh = SpreadsheetApp.getActiveSpreadsheet().getSheetByName(SHEET);
  const vals = sh ? sh.getDataRange().getValues().slice(1) : [];
  const count = (i) => vals.reduce((m, r) => { const k = String(r[i] || '—'); m[k] = (m[k] || 0) + 1; return m; }, {});
  const kun = vals.reduce((m, r) => { const k = String(r[0]).slice(0, 10); m[k] = (m[k] || 0) + 1; return m; }, {});
  const out = {
    jami: vals.length,
    ishtirokchi: new Set(vals.map(r => r[1])).size,
    kim: count(2), fan: count(3), kurs: count(4), yozuv: count(7), kun: kun,
    yangilangan: new Date().toISOString()
  };
  if (e && e.parameter && e.parameter.kalit === KALIT) {
    out.sorovlar = vals.slice(-200).reverse().map(r => ({ vaqt: r[0], kim: r[2], fan: r[3], sorov: String(r[6]).replace(/^'/, ''), yozuv: r[7] }));
  }
  return ContentService.createTextOutput(JSON.stringify(out)).setMimeType(ContentService.MimeType.JSON);
}
