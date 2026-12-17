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
