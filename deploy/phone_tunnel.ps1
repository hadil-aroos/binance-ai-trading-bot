# Open the dashboard on your phone from anywhere, through a Cloudflare quick tunnel.
#   powershell -ExecutionPolicy Bypass -File deploy\phone_tunnel.ps1
# Needs: the protected dashboard running (python dashboard.py --port 8051 --host 127.0.0.1)
# and DASHBOARD_TOKEN set in .env. The address changes every time this script starts.
$cf = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $cf) { $cf = "C:\Program Files (x86)\cloudflared\cloudflared.exe" }
& $cf tunnel --no-autoupdate --url http://127.0.0.1:8051
