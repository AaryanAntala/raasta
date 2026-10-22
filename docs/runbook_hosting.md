# Hosting runbook (task E5)

The public demo is one container: the API over precomputed runs and the web app. It needs no database and no GPU.
It contains no raw frames and no tokens; the API process itself imports no model library. **Video uploads are on**: a
visitor can add a dashcam video and GPS track, and the container analyses it on its CPU with ONNX Runtime and the
packed ONNX weights (`serve/data/weights`), after EgoBlur (TorchScript, so the image carries PyTorch) has blurred
faces and plates. That takes minutes per km (about 6 minutes per km on a laptop; more on a small
shared CPU), and one upload runs at a time, which is accepted for the demo. Plan for at least 2 vCPU, 8 GB of memory
and 20 GB of writable disk for frames and uploads (the size limit is 2 GB per video, `RAASTA_MAX_UPLOAD_MB`). The host
needs outbound internet: the analysis calls OpenStreetMap (Overpass) to find the road and the Copernicus Climate Data Store for rainfall.
Set `RAASTA_ALLOW_UPLOADS=0` to switch uploads off.

## 0. Deploy from the release (no re-run needed)
The model files and the packed NH-48 run are kept as assets of the GitHub release `data-v1` (private, like the
repository; checksums in the release notes). Anyone with repository access deploys the current version with:
```
git pull origin main
gh release download data-v1 -p raasta-serve-v1.zip -D .     # needs `gh auth login` once
rm -rf serve/data && unzip -q raasta-serve-v1.zip && rm raasta-serve-v1.zip   # -> serve/data/ (runs + weights)
(cd web && npm ci && npm run build)
uv run --with boto3 python notebooks/aws/host.py update     # `up` if no server is running (section 5)
```
`.env` must hold `CDSAPI_KEY` (see `.env.example`): `host.py` passes it to the server for the rainfall of uploaded
videos and stops if it is missing. `raasta-weights-v1.zip` in the same release holds the model files alone; unzip it
in the repository root (`data/weights/`) to run the app or the pipeline locally. After new models or a new run, pack
as in section 1, zip `serve/data` and `data/weights` the same way and publish them as the next release (`data-v2`).

## 1. Pack the runs to serve
```
uv run raasta api pack --corridor nh48_delhi_manesar --corridor synthetic --out serve/data
```
This copies the latest finished run of each corridor into `serve/data/runs/` (blurred frames included, raw-cache
paths blanked), the video-corridor definitions into `serve/data/corridors/` and the ONNX model weights into
`serve/data/weights/`. Check the sizes it prints; the NH-48 run is about 0.5 GB, almost all of it blurred frames.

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
session cookies; set by the image), `CDSAPI_KEY` (Copernicus Climate Data Store token, for the rainfall of an
uploaded corridor; pass it with `docker run -e CDSAPI_KEY=...` or `--env-file`, never bake it into the image).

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

## 5. Where the public demo runs now (8 October 2026)
One AWS server (`t3.large`, us-east-1, about $2 a day) started with `notebooks/aws/host.py up`: https://34-233-204-218.sslip.io
(a fixed Elastic IP; Caddy gets the HTTPS certificate for the sslip.io name). `host.py status` shows the boot log, `host.py redeploy`
replaces the server from the same bundle, and **`host.py down` terminates it, releases the address and deletes the bucket** (do this
when the demo is no longer needed; state is in `serve/host_state.json`). Hugging Face Docker Spaces were not used: they need a paid plan.
