"""Telegram notifications (optional). Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env.

    python main.py --telegram-chat-id   # after messaging your bot once: prints your chat id
    python main.py --test-notify        # sends a test message

Sending never blocks or crashes the bot. The token is part of Telegram's URL, so errors are reported
without the exception text (which would contain the URL).
"""
import threading
import time

import requests

API = "https://api.telegram.org/bot{token}/{method}"


class Notifier:
    def __init__(self, cfg, log=print):
        self.token = (cfg.telegram_bot_token or "").strip()
        self.chat_id = str(cfg.telegram_chat_id or "").strip()
        self.enabled = bool(self.token and self.chat_id)
        self.prefix = f"[{cfg.mode.upper()}{' FUTURES' if cfg.is_futures else ''}] "
        self.log = log
        self._last = {}  # rate limit per key

    def send(self, text, key=None, every_seconds=0, wait=False):
        """Send `text`. With `key`, at most one message per `every_seconds` for that key."""
        if not self.enabled:
            return False
        if key and every_seconds:
            now = time.time()
            if now - self._last.get(key, 0) < every_seconds:
                return False
            self._last[key] = now
        t = threading.Thread(target=self._post, args=(self.prefix + text,), daemon=True)
        t.start()
        if wait:
            t.join(15)
        return True

    def _post(self, text):
        try:
            r = requests.post(API.format(token=self.token, method="sendMessage"), timeout=10,
                              json={"chat_id": self.chat_id, "text": text[:4000],
                                    "disable_web_page_preview": True})
            if r.status_code != 200:
                self.log(f"Telegram: HTTP {r.status_code} ({_tg_error(r)})")
        except Exception as exc:  # never print exc itself: it contains the token in the URL
            self.log(f"Telegram: send failed ({type(exc).__name__})")


def _tg_error(r):
    try:
        return str(r.json().get("description", ""))[:120]
    except Exception:
        return ""


def find_chat_ids(token):
    """Chats that recently messaged the bot: [(chat_id, name)]."""
    r = requests.get(API.format(token=token, method="getUpdates"), timeout=15)
    if r.status_code != 200:
        raise RuntimeError(f"Telegram HTTP {r.status_code}: {_tg_error(r)} (is TELEGRAM_BOT_TOKEN right?)")
    seen = {}
    for u in r.json().get("result", []):
        msg = u.get("message") or u.get("channel_post") or {}
        chat = msg.get("chat") or {}
        if "id" in chat:
            seen[chat["id"]] = chat.get("title") or chat.get("username") or chat.get("first_name") or ""
    return list(seen.items())
