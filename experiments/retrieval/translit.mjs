import { createTransliterator } from 'lotin-kirill';
import fs from 'fs';
const t = createTransliterator();
const inp = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const out = inp.map(s => ({ kir: t.transliterate(s, { from: 'latin1995', to: 'cyrillic' }),
                           l26: t.transliterate(s, { from: 'latin1995', to: 'latin2026' }) }));
fs.writeFileSync(process.argv[3], JSON.stringify(out));
