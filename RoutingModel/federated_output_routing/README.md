# Federated Learning — Chest X-Ray Classification
**Flower + PyTorch + ResNet-18 + Docker**

## Architecture

```
┌─────────────────────────────────────────────────┐
│                  FL Server (FedAvg)              │
│              container: fl_server                │
│              port 8080                           │
└───────────┬──────────────┬──────────────┬────────┘
            │  Round 1..N  │              │
     ┌──────▼──────┐ ┌─────▼──────┐ ┌────▼───────┐
     │  Client 0   │ │  Client 1  │ │  Client 2  │
     │ 1/3 of data │ │ 1/3 data   │ │ 1/3 data   │
     └─────────────┘ └────────────┘ └────────────┘
```

**Each round:**
1. Server broadcasts global model weights to all 3 clients
2. Each client trains locally for 2 epochs on its data partition
3. Clients send updated weights back to server
4. Server aggregates with **FedAvg** (weighted average by dataset size)
5. Repeat for 10 rounds

## Dataset Setup

Place your dataset in the `data/` folder (same directory as `docker-compose.yml`):

```
federated-chest-xray/
├── data/
│   ├── train/
│   │   ├── COVID-19/
│   │   ├── Normal/
│   │   ├── Pneumonia/
│   │   └── Tuberculosis/
│   ├── val/
│   │   ├── COVID-19/
│   │   ├── Normal/
│   │   ├── Pneumonia/
│   │   └── Tuberculosis/
│   └── test/
│       ├── COVID-19/
│       ├── Normal/
│       ├── Pneumonia/
│       └── Tuberculosis/
├── server/
│   └── server.py
├── client/
│   └── client.py
├── Dockerfile
├── requirements.txt
└── docker-compose.yml
```

## Quick Start

### 1. Download your dataset from Google Drive
Use `gdown` or download manually and unzip into `data/`:
```bash
pip install gdown
gdown --folder https://drive.google.com/drive/folders/18QDDckRd0z_diAbRCyCNL3Bygi0P-bq6 -O ./data
```

### 2. Build and run
```bash
docker compose up --build
```

### 3. Watch the logs
```bash
# All containers at once
docker compose logs -f

# Just the server (see round aggregation)
docker compose logs -f server

# Just one client
docker compose logs -f client_0
```

### 4. Stop everything
```bash
docker compose down
```

## Configuration

All settings are in `docker-compose.yml` as environment variables:

| Variable       | Default      | Description                        |
|----------------|--------------|------------------------------------|
| `NUM_CLIENTS`  | 3            | Total number of clients            |
| `LOCAL_EPOCHS` | 2            | Local training epochs per round    |
| `BATCH_SIZE`   | 32           | Mini-batch size                    |
| `SERVER_ADDRESS` | server:8080 | Flower server address             |

To change the number of FL rounds, edit `server/server.py`:
```python
NUM_ROUNDS = 10   # ← change this
```

## GPU Support

If you have a GPU, add this to each client service in `docker-compose.yml`:
```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: 1
          capabilities: [gpu]
```

## Output

After training, the final global model weights can be saved by adding this to `server.py`:
```python
# In your strategy or after start_server
fl.server.start_server(...)
# Save: torch.save(model.state_dict(), "global_model.pth")
```
