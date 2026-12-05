# BLEBeacon Edge-to-Cloud Infrastructure (`edge_infra`)

Clean-room, zero-dependency **Go (`1.16+`)** reconstruction of the 3-tier BLE sensing, MQTT telemetry, and cloud collector architecture described in:

- D. Sikeridis, B. P. Rimal, I. Papapanagiotou, and M. Devetsikiotis, *"Unsupervised Crowd-Assisted Learning Enabling Location-Aware Facilities,"* IEEE IoT Journal, Vol. 5, No. 6, pp. 4699–4713, Dec. 2018.
- D. Sikeridis, I. Papapanagiotou, and M. Devetsikiotis, *"BLEBeacon: A Real-Subject Trial Dataset from Mobile Bluetooth Low Energy Beacons,"* arXiv:1802.08782, 2018 (Sec. III-C, IV).

---

## Components

| Package / Binary | Purpose |
| :--- | :--- |
| `pkg/ibeacon` | Decodes Apple iBeacon Manufacturer Specific Data (`0x4C00 0x0215`) from Bluetooth Core Spec LTV AD structures |
| `pkg/protocol` | Clean JSON MQTT messages on `ble/rssi`, `ble/presence`, and `ble/heartbeat` |
| `pkg/mqttlite` | Minimal OASIS MQTT v3.1.1 QoS-0/QoS-1 broker and client built strictly on Go stdlib (`net`) |
| `pkg/scanner` | Raspberry Pi edge node: forwards RSSI packets, tracks 30 s Check-In/Check-Out proximity sessions via a `map`, emits heartbeats, and decodes BlueZ hex HCI streams |
| `pkg/hub` | Cloud collector serving `/`, `/api/v1/scanners`, `/api/v1/rssi`, `/api/v1/presence` and writing CRAWDAD-compatible `RSSI Report.csv` + `Check-In Check-Out Report.csv` directly consumable by `blegmm` |
| `cmd/cloud-hub` | Runs the MQTT broker + HTTP API + optional CRAWDAD CSV sink |
| `cmd/edge-scanner` | Runs the edge node (reads BlueZ hex stream from stdin or runs `--simulate`) |

---

## Quickstart

```bash
# Run vet and unit/integration tests
cd edge_infra
go vet ./...
go test -v ./...

# Terminal 1: start cloud hub (MQTT + HTTP status API + CSV sink)
go run ./cmd/cloud-hub --mqtt-listen 127.0.0.1:1883 --http-listen 127.0.0.1:8080 --out-dir ./capture_csv

# Terminal 2: send simulated edge scanner frames (RSSI + 30s presence exit + heartbeat)
go run ./cmd/edge-scanner --scanner-id rpi-00 --broker 127.0.0.1:1883 --simulate
```

### Cross-Compile for Raspberry Pi (ARMv7)

```powershell
$env:GOOS = "linux"; $env:GOARCH = "arm"; $env:GOARM = "7"
go build -o edge-scanner ./cmd/edge-scanner
go build -o cloud-hub    ./cmd/cloud-hub
```

On a Raspberry Pi running BlueZ, pipe raw hex advertising frames into `edge-scanner` (`--uuid-filter <32-hex-uuid>`). Environment variables `SCANNER_ID`, `MQTT_BROKER`, `MQTT_USER`, `MQTT_PASS`, and `BEACON_UUID` override CLI defaults so no secrets live in code.
