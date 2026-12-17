/* =====================================================================
   SOʻROVNOMA SOZLAMALARI — faqat shu faylni tahrirlang.
   Matnlarni qoʻshtirnoq ichida yozing, har bir qatordan keyin vergul qoʻying.
   ===================================================================== */
window.SOZLAMALAR = {

  // 1) Google Apps Script veb-ilovasi manzili (yoʻriqnoma, 3-qadam).
  //    Boʻsh qolsa, sahifa SINOV rejimida ishlaydi va javoblar hech qayerga yuborilmaydi.
  MANZIL: "",

  // 2) Fanlar va ularning mavzulari (hujjatlari yigʻilgan fanlar).
  //    Talaba fanni tanlaganda shu mavzular koʻrsatiladi — u qaysi mavzular haqida
  //    soʻrov yozishini biladi. Mavzular 5–15 ta boʻlsa yetarli.
  FANLAR: [
    // { nom: "Dasturlash asoslari", mavzular: ["Oʻzgaruvchilar", "Shart operatorlari", "Sikllar", "Funksiyalar", "Roʻyxatlar"] },
    // { nom: "Maʼlumotlar bazasi",  mavzular: ["Relyatsion model", "SQL soʻrovlari", "Normallashtirish"] },
  ],

  // 3) Maqsadlar (natijalar sahifasida koʻrinadi). Odatda oʻzgartirish shart emas.
  MAQSAD: { jami: 100, kamida: 50, kirill: 0.15, har_fan: 5 }
};
