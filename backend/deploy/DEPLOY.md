# Deploy the backend on a VM

Result: `https://<name>.duckdns.org` -> Caddy (automatic HTTPS) -> FastAPI container.

## 1. VM (VM owner)
Ubuntu 22.04/24.04 with at least 4 GB RAM (production: Google Cloud Compute Engine, Singapore, 8 GB),
inbound ports 22, 80, 443 (on Google Cloud: tick "Allow HTTP/HTTPS traffic"), static public IP, budget alert ~50 USD.
Keep it running until 12/12. Connect with the console's browser SSH button or `ssh <user>@<VM_IP>`.

## 2. Domain
duckdns.org -> your subdomain -> set "current ip" to the VM IP -> update ip.
Check on your laptop: `nslookup <name>.duckdns.org` shows the VM IP.

## 3. One-time setup (on the VM)
```bash
ssh <user>@<VM_IP>                                         # or the console's browser SSH
git clone https://github.com/<owner>/<repo>.git shopsafe   # private repo: use a read-only token as password
bash shopsafe/backend/deploy/setup.sh
exit
```

## 4. Secrets (on the VM, never committed)
```bash
ssh <user>@<VM_IP>
cd shopsafe/backend
cp .env.example .env && nano .env                  # GROQ_API_KEY=..., MOCK_MODE=false
echo "DOMAIN=<name>.duckdns.org" > deploy/.env
```

## 5. Deploy (first time and every update)
```bash
cd ~/shopsafe/backend/deploy
git pull && docker compose up -d --build           # first build ~5-10 min (packages + ~1.1 GB models)
docker compose logs -f backend                     # wait for "ML load finished", then Ctrl+C
```

## 6. Check (on your laptop)
`python scripts\smoke_test.py https://<name>.duckdns.org` -> all checks pass.
Then add an UptimeRobot monitor on `https://<name>.duckdns.org/health` every 5 min with email alert.

## Everyday (on the VM, in backend/deploy)
| What | Command |
|---|---|
| Status | `docker compose ps` |
| Logs | `docker compose logs -f --tail 100 backend` (or `caddy`) |
| Restart | `docker compose restart backend` |
| Memory | `docker stats --no-stream`, `free -h` |

## If something fails
- Caddy log says challenge/certificate failed: DuckDNS IP wrong, or ports 80/443 closed in the cloud firewall.
- Backend keeps restarting: `docker compose logs backend`; usually a bad `.env` value or out of memory.
- `/health` shows `llm_provider: template`: GROQ_API_KEY missing/wrong; fix `.env`, then `docker compose up -d`.
