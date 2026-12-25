# Deploying Semantic Compass on DreamCompute (CPU-Only)

This guide deploys the non-generative CPU web app onto an isolated DreamCompute OpenStack VM with automatic HTTPS via Caddy.

## 1. Recommended DreamCompute Instance Sizing
Because both truncated ONNX models use 8-bit weight-only compression and the runtime uses zero PyTorch/CUDA:
- **RAM**: **4 GB** (`gp1.sublarge`, 2 vCPU / 4 GB RAM) recommended for comfortable headroom under concurrent public traffic (~1.2–1.5 GB resident footprint for both models + both 40k-lemma indexes).
- **Disk**: 20 GB (default root volume is plenty; models + indexes are ~1 GB total).
- **OS**: Ubuntu 24.04 LTS.
- **Security Group**: Allow inbound `TCP 22` (SSH, restricted to your IP), `TCP 80` (HTTP/ACME), and `TCP 443` (HTTPS).

## 2. Build Artifacts Locally (Once)
Building the 40k-lemma indexes and exporting the truncated ONNX models is fastest on your local GPU workstation:
```bash
python scripts/download_assets.py
python scripts/build_index.py
python scripts/export_onnx.py
```
This populates `data/index/` and `data/models/onnx/`.

## 3. Prepare the DreamCompute VM
SSH into your new Ubuntu VM and install Docker Engine + Compose:
```bash
sudo apt-get update && sudo apt-get install -y ca-certificates curl rsync
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER
# Log out and back in so docker group takes effect
```

Clone the repository onto the VM:
```bash
git clone <your-repo-url> ~/llm-writing-tools
cd ~/llm-writing-tools
```

## 4. Sync the Prebuilt Artifacts to the VM
From your local workstation, copy `data/index/` and `data/models/onnx/` (do **not** copy `data/models/hf_cache/` or `data/raw/`):
```bash
rsync -avz --progress data/index/ ubuntu@<DREAMCOMPUTE_IP>:~/llm-writing-tools/data/index/
rsync -avz --progress data/models/onnx/ ubuntu@<DREAMCOMPUTE_IP>:~/llm-writing-tools/data/models/onnx/
```

## 5. Point DNS & Launch with Automatic HTTPS
Point an `A` record for `semanticcompass.com` (and optionally `www.semanticcompass.com`) to your server IP, then on the VM:
```bash
cd ~/llm-writing-tools
cat <<'EOF' > .env
SITE_DOMAIN=semanticcompass.com
CORS_ORIGINS=https://semanticcompass.com,https://www.semanticcompass.com
EOF

docker compose up -d --build
```
`docker-compose.yml` mounts `./data/index` and `./data/models/onnx` read-only into the container (so future code rebuilds take seconds without copying 1.18 GB of artifacts), and Caddy automatically provisions and renews a Let's Encrypt TLS certificate on ports 80/443.

> **Testing without a domain yet?** Set `SITE_DOMAIN=:80` in `.env` and access `http://<SERVER_IP>` directly.

## 6. Verify Live Deployment
```bash
curl https://semanticcompass.com/api/health
curl https://semanticcompass.com/api/transparency
```
Verify `"zero_token_generation": true`, `"pytorch_loaded": false`, and `"no_lm_head_verified": true` on both models.
