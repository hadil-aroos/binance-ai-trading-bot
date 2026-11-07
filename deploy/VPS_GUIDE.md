# Run the bot 24/7 on a VPS

A VPS is a small Linux computer in a data centre that never sleeps. Once set up, the bot runs there
around the clock, starts again by itself after a reboot, and restarts within 30 seconds if it crashes.
Your laptop can be closed or switched off.

Time needed: about 20 minutes. Commands marked **PC** run in PowerShell on your laptop, in the project
folder (`C:\path\to\binance_ai_bot`). Commands marked **VPS** run on the server.

---

## 1. Rent a server

Any provider works. Pick:

- **Ubuntu 24.04** (or 22.04)
- **1 GB RAM** or more (the setup adds swap memory automatically on small servers)
- **A region in Europe or Asia, NOT the USA.** Binance blocks US IP addresses; the setup checks this
  and tells you if your server is blocked.

Typical choices: Hetzner (Germany/Finland), DigitalOcean, Vultr or Linode (Frankfurt, Amsterdam,
Singapore), or Oracle Cloud "Always Free" (choose a non-US home region). Small servers cost roughly
$4-6 a month; Oracle's free tier costs nothing.

### SSH key (recommended, instead of a password)

**PC** - create a key once (press Enter to accept the defaults):

```powershell
ssh-keygen -t ed25519
```

Then show the public key and paste it into the provider's "SSH keys" box when you create the server:

```powershell
Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub
```

When the server is ready, note its **IP address** and **user** (usually `root`; on Oracle `ubuntu`).
Check you can log in (type `yes` the first time):

```powershell
ssh root@YOUR_SERVER_IP
```

Type `exit` to come back to your PC.

---

## 2. Stop the bot on your laptop

Only one copy should trade at a time. Stop the bot running on the laptop (Ctrl+C in its terminal, or
end the Claude session that started it). Its open positions are saved in `state.json` and move to the
server with the upload.

---

## 3. Upload the bot

**PC:**

```powershell
powershell -ExecutionPolicy Bypass -File deploy\upload.ps1 -Server root@YOUR_SERVER_IP
```

This sends the code, your `.env` (with the Gemini key, encrypted over SSH), `state.json` and
`decisions.jsonl`. It does not send `.venv`.

---

## 4. Install and start

**PC** - log in:

```powershell
ssh root@YOUR_SERVER_IP
```

**VPS:**

```bash
cd ~/binance_ai_bot && bash deploy/setup.sh
```

The setup installs Python and the libraries, checks that Binance answers from this server, runs the
offline tests, and starts two services:

| Service | What it is |
|---|---|
| `binance-bot` | the trading bot |
| `binance-dashboard` | the dashboard, only reachable from the server itself (port 8050) |

If it prints `FAIL Binance ... (HTTP 451)`, the server's region is blocked: make a server in another
region and repeat from step 3.

---

## 5. Open the dashboard

The dashboard is deliberately not open to the internet. Reach it through an encrypted SSH tunnel.

**PC** - leave this running in its own PowerShell window:

```powershell
ssh -N -L 8050:127.0.0.1:8050 root@YOUR_SERVER_IP
```

Then open **http://127.0.0.1:8050** in your browser, as before. Close the window to close the tunnel;
the bot keeps running either way.

---

## Everyday commands (VPS, inside `~/binance_ai_bot`)

| Command | Does |
|---|---|
| `bash deploy/botctl.sh status` | are the bot and dashboard running? |
| `bash deploy/botctl.sh logs` | live bot log: scans, council decisions, trades (Ctrl+C to leave) |
| `bash deploy/botctl.sh trades` | the last opened/closed trades and funding payments |
| `bash deploy/botctl.sh restart` | restart after editing `.env` or uploading new code |
| `bash deploy/botctl.sh stop` | stop trading (positions stay saved; `start` resumes) |
| `nano .env` | change settings (leverage, limits, keys); then `restart` |

## Updating the code later

**PC** (this keeps the server's own `.env`, `state.json` and trade history):

```powershell
powershell -ExecutionPolicy Bypass -File deploy\upload.ps1 -Server root@YOUR_SERVER_IP -CodeOnly
```

**VPS:**

```bash
cd ~/binance_ai_bot && bash deploy/botctl.sh test && bash deploy/botctl.sh restart
```

## Good to know

- **Stops are checked every 30 s** by a separate thread, even while the council is meeting, and the
  first check runs immediately after any restart.
- **A restart takes ~30 s** (crash) or a minute or two (server reboot). During that gap nothing is
  watched. For real money, exchange-side stop orders would remove that gap; paper trading is fine.
- **Security:** keep `.env` private (the setup makes it readable only by its owner), use SSH keys, and
  never open port 8050 to the internet - the tunnel is the safe way in.
- The server's clock is UTC, like the bot. Daily limits reset at 00:00 UTC.
