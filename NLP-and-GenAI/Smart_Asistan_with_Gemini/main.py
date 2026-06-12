import re
from datetime import datetime
from typing import Optional, Tuple, List, Dict, Any

from assistant import get_gemini_response, GeminiError
from database import (
    initalize_db,
    add_event,
    add_note,
    get_notes,
    get_events,
    delete_note,
    delete_event,
)


SYSTEM_INSTRUCTION = """
Sen bir akıllı asistansın. Kullanıcı notlar ve etkinlikler hakkında konuşabilir.
Kısa, net ve kullanıcı dostu cevap ver. Gereksiz uzun anlatma.
Kullanıcı Türkçe yazıyor, Türkçe cevap ver.
"""


def normalize_date(date_str: str) -> Optional[str]:
    """
    Kullanıcının girdiği tarihi YYYY-MM-DD'e çevirmeye çalışır.
    Kabul edilen örnekler:
    - 2027-12-15
    - 15.12.2027
    - 15/12/2027
    - 15-12-2027
    """
    s = (date_str or "").strip()
    if not s:
        return None

    # Direkt ISO
    for fmt in ("%Y-%m-%d",):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass

    # TR formatları
    for fmt in ("%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass

    return None


def print_help():
    print("\nKomutlar:")
    print("  - not ekle")
    print("  - etkinlik ekle")
    print("  - notları göster")
    print("  - etkinlikleri göster")
    print("  - not sil <id>")
    print("  - etkinlik sil <id>")
    print("  - sohbet et")
    print("  - çıkış")
    print("\nDoğal dil örnekleri:")
    print('  "not ekle: yarın su al"')
    print('  "15.02.2026 tarihinde toplantı ekle: saat 10"')
    print('  "notlarımı özetle"')
    print('  "etkinlikleri listele"\n')


def try_rule_based_command(user_text: str) -> Tuple[Optional[str], bool]:
    """
    Kural tabanlı hızlı komut yakalama.
    Return:
      (reply_text, handled)
    """
    text = user_text.strip()

    # 1) Not ekle: "not ekle: xxx"
    m = re.match(r"^\s*not\s*ekle\s*[:\-]\s*(.+)$", text, re.IGNORECASE)
    if m:
        content = m.group(1).strip()
        add_note(content)
        return "✅ Not kaydedildi.", True

    # 2) Etkinlik ekle: "etkinlik ekle: açıklama | 15.12.2027"
    # veya "15.12.2027 tarihinde etkinlik ekle: açıklama"
    m = re.match(r"^\s*etkinlik\s*ekle\s*[:\-]\s*(.+)\s*\|\s*(.+)$", text, re.IGNORECASE)
    if m:
        event = m.group(1).strip()
        date_raw = m.group(2).strip()
        d = normalize_date(date_raw)
        if not d:
            return "❌ Tarih formatı anlaşılmadı. Örnek: 15.12.2027 veya 2027-12-15", True
        add_event(event, d)
        return f"✅ Etkinlik eklendi: {d} - {event}", True

    m = re.match(r"^\s*(.+?)\s*tarihinde\s*etkinlik\s*ekle\s*[:\-]\s*(.+)$", text, re.IGNORECASE)
    if m:
        date_raw = m.group(1).strip()
        event = m.group(2).strip()
        d = normalize_date(date_raw)
        if not d:
            return "❌ Tarih formatı anlaşılmadı. Örnek: 15.12.2027 veya 2027-12-15", True
        add_event(event, d)
        return f"✅ Etkinlik eklendi: {d} - {event}", True

    # 3) Listeleme kısa yolları
    if re.search(r"\bnot(lar(ı|imi|ımı))?\b.*\b(göster|listele)\b", text, re.IGNORECASE) or text.lower() == "notları göster":
        notes = get_notes()
        if not notes:
            return "Henüz not yok.", True
        lines = ["📝 Notlar:"]
        for nid, content, created_at in notes:
            lines.append(f"- ({nid}) [{created_at}] {content}")
        return "\n".join(lines), True

    if re.search(r"\b(etkinlik|takvim)\b.*\b(göster|listele)\b", text, re.IGNORECASE) or text.lower() == "etkinlikleri göster":
        events = get_events()
        if not events:
            return "Henüz etkinlik yok.", True
        lines = ["📅 Etkinlikler:"]
        for eid, event, event_date in events:
            lines.append(f"- ({eid}) {event_date} - {event}")
        return "\n".join(lines), True

    # 4) Silme komutları
    m = re.match(r"^\s*not\s*sil\s+(\d+)\s*$", text, re.IGNORECASE)
    if m:
        nid = int(m.group(1))
        ok = delete_note(nid)
        return ("✅ Not silindi." if ok else "❌ Böyle bir not bulunamadı."), True

    m = re.match(r"^\s*etkinlik\s*sil\s+(\d+)\s*$", text, re.IGNORECASE)
    if m:
        eid = int(m.group(1))
        ok = delete_event(eid)
        return ("✅ Etkinlik silindi." if ok else "❌ Böyle bir etkinlik bulunamadı."), True

    # 5) Özetleme: Notlarımı özetle
    if re.search(r"\b(notlar(ı|imi|ımı))\b.*\b(özetle|özet)\b", text, re.IGNORECASE):
        notes = get_notes(limit=30)
        if not notes:
            return "Özetlenecek not yok.", True
        joined = "\n".join([f"- {content}" for _, content, _ in notes])
        prompt = f"Aşağıdaki notları kısa madde madde özetle:\n{joined}"
        try:
            ans = get_gemini_response(prompt, system_instruction=SYSTEM_INSTRUCTION, max_output_tokens=300)
            return ans, True
        except GeminiError as e:
            return f"❌ Gemini hatası: {e}", True

    # 6) Takvim özetleme
    if re.search(r"\b(etkinlik|takvim)\b.*\b(özetle|özet)\b", text, re.IGNORECASE):
        events = get_events(limit=50)
        if not events:
            return "Özetlenecek etkinlik yok.", True
        joined = "\n".join([f"- {event_date}: {event}" for _, event, event_date in events])
        prompt = f"Aşağıdaki etkinlikleri tarihe göre gruplayıp kısa özetle:\n{joined}"
        try:
            ans = get_gemini_response(prompt, system_instruction=SYSTEM_INSTRUCTION, max_output_tokens=350)
            return ans, True
        except GeminiError as e:
            return f"❌ Gemini hatası: {e}", True

    return None, False


def gemini_intent_router(user_text: str) -> Optional[str]:
    """
    Eğer kullanıcı serbest konuşuyorsa, Gemini ile niyet çıkarıp basit aksiyon alabiliriz.
    Bu fonksiyon:
      - Not/etkinlik eklemek istiyorsa gerekli bilgileri ister veya eksikse uyarır
      - Aksi halde normal sohbet yanıtı döner
    """
    notes = get_notes(limit=10)
    events = get_events(limit=10)

    notes_preview = "\n".join([f"- ({nid}) {content}" for nid, content, _ in notes]) if notes else "Yok"
    events_preview = "\n".join([f"- ({eid}) {event_date} {event}" for eid, event, event_date in events]) if events else "Yok"

    router_instruction = """
Kullanıcının mesajından niyet çıkar.
Şu JSON formatında cevap ver:
{
  "intent": "ADD_NOTE" | "ADD_EVENT" | "LIST_NOTES" | "LIST_EVENTS" | "CHAT",
  "note_content": "...",          // intent ADD_NOTE ise
  "event_title": "...",           // intent ADD_EVENT ise
  "event_date": "YYYY-MM-DD"      // intent ADD_EVENT ise
}
Eğer tarih anlayamazsan event_date null yap.
JSON dışında hiçbir şey yazma.
"""

    prompt = f"""
KULLANICI MESAJI:
{user_text}

MEVCUT NOTLAR (son 10):
{notes_preview}

MEVCUT ETKİNLİKLER (son 10):
{events_preview}
""".strip()

    try:
        raw = get_gemini_response(
            prompt,
            system_instruction=router_instruction,
            temperature=0.0,
            max_output_tokens=220,
        )
    except GeminiError as e:
        return f"❌ Gemini hatası: {e}"

    # JSON parse
    try:
        data = raw.strip()
        # Bazı modeller json'u ``` ile sarabilir, temizle:
        data = re.sub(r"^```(json)?", "", data).strip()
        data = re.sub(r"```$", "", data).strip()
        obj = __import__("json").loads(data)
    except Exception:
        # Router bozulursa direk sohbet gibi davran
        try:
            ans = get_gemini_response(user_text, system_instruction=SYSTEM_INSTRUCTION, max_output_tokens=350)
            return ans
        except GeminiError as e:
            return f"❌ Gemini hatası: {e}"

    intent = obj.get("intent", "CHAT")
    if intent == "LIST_NOTES":
        reply, _ = try_rule_based_command("notları göster")
        return reply
    if intent == "LIST_EVENTS":
        reply, _ = try_rule_based_command("etkinlikleri göster")
        return reply
    if intent == "ADD_NOTE":
        content = (obj.get("note_content") or "").strip()
        if not content:
            return "Not eklemek istiyor gibisin ama içerik boş. Örnek: `not ekle: yarın su al`"
        add_note(content)
        return "✅ Not kaydedildi."
    if intent == "ADD_EVENT":
        title = (obj.get("event_title") or "").strip()
        date_raw = obj.get("event_date")
        if not title:
            return "Etkinlik eklemek istiyor gibisin ama açıklama yok. Örnek: `etkinlik ekle: toplantı | 15.12.2027`"
        if not date_raw:
            return "Etkinlik için tarih eksik. Örnek: `15.12.2027 tarihinde etkinlik ekle: toplantı`"
        d = normalize_date(str(date_raw))
        if not d:
            return "Tarihi anlayamadım. Örnek formatlar: 15.12.2027 veya 2027-12-15"
        add_event(title, d)
        return f"✅ Etkinlik eklendi: {d} - {title}"

    # CHAT
    try:
        ans = get_gemini_response(user_text, system_instruction=SYSTEM_INSTRUCTION, max_output_tokens=350)
        return ans
    except GeminiError as e:
        return f"❌ Gemini hatası: {e}"


def main():
    initalize_db()
    print("Akıllı asistana hoşgeldiniz 👋")
    print_help()

    # Mini sohbet geçmişi (çok uzatmadan)
    history: List[Dict[str, Any]] = []

    while True:
        user_input = input(">> ").strip()
        if not user_input:
            continue

        low = user_input.lower().strip()

        if low in ("çıkış", "exit", "quit", "q"):
            print("Görüşürüz 👋")
            break

        if low in ("help", "yardım", "komutlar"):
            print_help()
            continue

        if low == "sohbet et":
            print("Sohbet modundasın. Çıkmak için `sohbeti bitir` yaz.")
            while True:
                msg = input("(sohbet) >> ").strip()
                if not msg:
                    continue
                if msg.lower() in ("sohbeti bitir", "çık", "exit"):
                    print("Sohbet modu kapandı.")
                    break

                # Kural tabanlı şeyleri sohbet içinde de yakala
                reply, handled = try_rule_based_command(msg)
                if handled and reply:
                    print(reply)
                    continue

                # Sohbet geçmişi ile yanıtla (kısa tutuyoruz)
                try:
                    ans = get_gemini_response(
                        msg,
                        system_instruction=SYSTEM_INSTRUCTION,
                        history=history[-6:],  # son 6 mesajı taşı
                        max_output_tokens=400,
                    )
                    print(ans)
                    # history güncelle
                    history.append({"role": "user", "parts": [{"text": msg}]})
                    history.append({"role": "model", "parts": [{"text": ans}]})
                except GeminiError as e:
                    print(f"❌ Gemini hatası: {e}")
            continue

        # Önce hızlı kural tabanlı komutlar
        reply, handled = try_rule_based_command(user_input)
        if handled:
            if reply:
                print(reply)
            continue

        # Eğer kullanıcı direkt menü komutlarıyla ilerlemek istiyorsa:
        if low == "not ekle":
            content = input("Not içeriği nedir? ").strip()
            try:
                add_note(content)
                print("✅ Not başarıyla kaydedildi.")
            except Exception as e:
                print(f"❌ Hata: {e}")
            continue

        if low == "etkinlik ekle":
            event = input("Etkinlik açıklaması? ").strip()
            date_raw = input("Etkinlik tarihi? (15.12.2027 veya 2027-12-15) ").strip()
            d = normalize_date(date_raw)
            if not d:
                print("❌ Tarih formatı anlaşılmadı.")
                continue
            try:
                add_event(event, d)
                print("✅ Etkinlik eklendi.")
            except Exception as e:
                print(f"❌ Hata: {e}")
            continue

        if low == "notları göster":
            reply, _ = try_rule_based_command("notları göster")
            print(reply)
            continue

        if low == "etkinlikleri göster":
            reply, _ = try_rule_based_command("etkinlikleri göster")
            print(reply)
            continue

        # Buraya geldiyse: doğal dil / sohbet
        # Router ile intent çıkaralım (Gemini çalışmıyorsa hata döner)
        response = gemini_intent_router(user_input)
        if response:
            print(response)
        else:
            print("Anlayamadım. `yardım` yazarak komutları görebilirsin.")


if __name__ == "__main__":
    main()