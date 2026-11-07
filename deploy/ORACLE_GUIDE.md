# Run the bot 24/7 on Oracle Cloud (Always Free)

Oracle's Always Free tier includes a server that never sleeps, at no cost. About 30 minutes, once.
Commands marked **PC** run in PowerShell in `C:\path\to\binance_ai_bot`; **Server** after you log in.

---

## 1. Create the account (you do this)

1. Go to **https://signup.cloud.oracle.com**
2. Fill in your details. A card is required for identity checks; Always Free resources are not charged.
3. **Home region: choose one outside the USA**, close to you, for example **Singapore**, **Mumbai**,
   **Tokyo** or **Frankfurt**. This choice is permanent, free servers only exist in the home region, and
   Binance blocks US servers.
4. Wait for the "account ready" email (minutes, sometimes an hour), then sign in at **https://cloud.oracle.com**.

## 2. Make an SSH key on your PC (once)

**PC** (press Enter at every question):
```powershell
ssh-keygen -t ed25519
Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub
```
Copy the line it prints (starts with `ssh-ed25519`). You paste it in step 3.

## 3. Create the free server

In the Oracle console: **menu (top left) -> Compute -> Instances -> Create instance**

| Setting | Choose |
|---|---|
| Name | `trading-bot` |
| Image | **Change image -> Ubuntu -> Canonical Ubuntu 24.04** |
| Shape | **Change shape -> Ampere -> VM.Standard.A1.Flex**, **1 OCPU, 6 GB memory** (Always Free) |
| Networking | keep the defaults (new network, **public subnet**, **assign a public IPv4 address**) |
| SSH keys | **Paste public keys** -> paste the line from step 2 |

Click **Create**. When it shows **Running**, copy the **Public IP address**.

- *"Out of capacity"* for Ampere: try another *Availability domain* in the same screen, try again later, or
  pick the AMD shape **VM.Standard.E2.1.Micro** (also Always Free; 1 GB is enough, the setup adds swap).
- The login user on Ubuntu images is **`ubuntu`**.
- Only port 22 (SSH) is open, which is all we need.

Check you can log in (type `yes` the first time), then `exit`:
```powershell
ssh ubuntu@YOUR_SERVER_IP
```

## 4. Move the bot to the server

1. **Stop the bot on your laptop first**, so two bots never trade the same account (Ctrl+C in its tab).
2. **PC** - upload code, `.env` (your keys, sent encrypted over SSH), positions and history:
   ```powershell
   powershell -ExecutionPolicy Bypass -File deploy\upload.ps1 -Server ubuntu@YOUR_SERVER_IP
   ```
3. **Server** - install and start everything:
   ```powershell
   ssh ubuntu@YOUR_SERVER_IP
   ```
   ```bash
   cd ~/binance_ai_bot && bash deploy/setup.sh
   ```
   It installs Python, checks Binance is reachable from the server, runs the tests, and starts two
   services that start on boot and restart themselves if they crash: the **bot** and the **dashboard**.

## 5. Dashboard on your phone

Use the separate **home-wifi-share** project on the server: run `wifi_share.py --port 8050` and its
`linux/install_tunnel.sh` (see its README). It puts a key-protected link in front of the dashboard.

## Everyday commands (Server, in `~/binance_ai_bot`)

| Command | Does |
|---|---|
| `bash deploy/botctl.sh status` | are bot and dashboard running? |
| `bash deploy/botctl.sh logs` | live bot log (Ctrl+C to leave) |
| `bash deploy/botctl.sh trades` | recent opened / closed / added trades |
| `bash deploy/botctl.sh check` | test the Gemini and Groq keys |
| `bash deploy/botctl.sh restart` | after changing `.env` or uploading new code |

Updating the code later - **PC**, then **Server**:
```powershell
powershell -ExecutionPolicy Bypass -File deploy\upload.ps1 -Server ubuntu@YOUR_SERVER_IP -CodeOnly
```
```bash
cd ~/binance_ai_bot && bash deploy/botctl.sh test && bash deploy/botctl.sh restart
```

## Good to know

- **Idle reclaim:** Oracle may reclaim Always Free servers that sit almost idle for 7 days. The bot keeps
  the server busy enough in practice; upgrading the account to "Pay As You Go" removes the rule entirely
  and Always Free resources stay free.
- Your laptop can now sleep, close or travel. Leave its bot **stopped** from now on.
