# Hosting runbook (task E5)

The public demo is one container: the API over precomputed runs (and the web app once it is built). It needs no
database and no GPU, and it contains no detector libraries, no raw frames and no tokens.

## 1. Pack the runs to serve
```
uv run raasta api pack --corridor nh48_delhi_manesar --corridor synthetic --out serve/data
```
This copies the latest finished run of each corridor into `serve/data/runs/` (blurred frames included, raw-cache
paths blanked). Check the sizes it prints; the NH-48 run is about 0.5 GB, almost all of it blurred frames.

## 2. Build and run locally
```
(cd web && npm ci && npm run build)   # the web app, served by the API from web/dist
docker build -t raasta:latest .
docker run --rm -p 8000:8000 raasta:latest
curl http://localhost:8000/health
```
Open `http://localhost:8000/docs` for the interactive API description.

Settings (environment variables): `RAASTA_CORRIDORS` (comma-separated ids to serve; default: every packed corridor),
`RAASTA_CORS_ORIGINS` (comma-separated origins allowed to call the API from a browser), `RAASTA_ENV=hosted` (secure
session cookies; set by the image).

## 3. Run on any VM
Install Docker, copy the image (`docker save raasta:latest | gzip > raasta.tar.gz`, then `docker load` on the VM) or
build it there, and run it behind a reverse proxy that terminates HTTPS (for example Caddy, which obtains a
certificate automatically):
```
docker run -d --restart unless-stopped -p 127.0.0.1:8000:8000 --name raasta raasta:latest
# Caddyfile:  demo.example.org { reverse_proxy 127.0.0.1:8000 }
```
Session cookies are marked `Secure` in hosted mode, so the site must be served over HTTPS.

## 4. Hugging Face Space (backup host)
Create a Docker Space, push this repository's `Dockerfile` with the packed `serve/data` (use Git LFS for the frames),
and set the Space's port to 8000 (`app_port: 8000` in the Space README front matter).

## What is public
Every endpoint is read-only over the packed results except: `POST /corridors/{id}/plan` (solved live, rate-limited to
30 requests per minute per address, budget bounded), reviews and the audit log (kept per browser session in memory,
never changing the results; `POST /reset-demo` clears a session). Only blurred frames are served.
