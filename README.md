# IDS_Botnet — Botnet Flow Extraction & Detection CLI

This repository contains tools for extracting network flow features from PCAPs (via CICFlowMeter), preprocessing flows, and running ML-based detection (Random Forest, LightGBM, XGBoost, etc.). It also includes helpers for replaying PCAPs and running end-to-end predictions.

Contents
- `src/pcap_replay_simulator.py` — replay a pcap onto a network interface (scapy/tcpreplay), optional detector monitor
- `src/pcap_predict_direct.py` — run complete pipeline: run CICFlowMeter jar on a pcap, preprocess features, and produce predictions
- `src/predict_from_features.py` — read flow CSV(s), run preprocessing and model prediction (useful when flows are already extracted)
- `src/capture_and_predict.py` — main extraction + preprocess + predict pipeline (existing core)
- `Dockerfile` / `.dockerignore` — containerize the CLI for reproducible runs

Quick start (local)
1. Set up Python environment (recommended virtualenv)
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Make sure you have Java installed (JRE) to run CICFlowMeter's SimpleFlowMeter jar. Build or obtain the jar and native jnetpcap libraries (Windows / Linux) from the `CICFlowMeter` subfolder.

3. Example: run end-to-end prediction for a PCAP (replace paths as needed)
   ```powershell
   python src\pcap_predict_direct.py \
     --pcap input\sample.pcap \
     --jar ..\CICFlowMeter\target\SimpleFlowMeterV4-0.0.4-SNAPSHOT-jar-with-dependencies.jar \
     --java-lib-path ..\CICFlowMeter\jnetpcap\win\jnetpcap-1.4.r1425 \
     --models-dir models --flows-out output --model-type rf
   ```

4. If you already have flow CSVs (CICFlowMeter outputs), predict from features:
   ```powershell
   python src\predict_from_features.py --flow-dir output\pcap1 --models-dir models --model-type rf --out-dir output_predictions
   ```

Replay a PCAP (for simulation / tcpreplay integration)
```powershell
python src\pcap_replay_simulator.py --pcap input\sample.pcap --iface "Ethernet" --no-timing --batch-size 5000 --progress-interval 50000 --start-detector --duration 60 --detector-jar "..\CICFlowMeter\target\SimpleFlowMeterV4-0.0.4-SNAPSHOT-jar-with-dependencies.jar" --detector-java-lib "..\CICFlowMeter\jnetpcap\win\jnetpcap-1.4.r1425" --detector-models models --flows-out output
```

Docker (recommended for reproducible environment)
1. Build image (from repo root):
   ```powershell
   docker build -t ids-botnet:latest .
   ```

2. Run the container for direct PCAP processing (mount required directories):
   ```powershell
   docker run --rm \
     -v ${PWD}/CICFlowMeter:/app/CICFlowMeter \
     -v ${PWD}/models:/app/models \
     -v ${PWD}/input:/app/input \
     -v ${PWD}/output:/app/output \
     ids-botnet:latest \
     --pcap /app/input/sample.pcap \
     --jar /app/CICFlowMeter/target/SimpleFlowMeterV4-0.0.4-SNAPSHOT-jar-with-dependencies.jar \
     --java-lib-path /app/CICFlowMeter/jnetpcap/linux/jnetpcap-1.4.r1425 \
     --models-dir /app/models --flows-out /app/output --model-type rf
   ```

Notes & Troubleshooting
- Java / jnetpcap native libraries: The flow extractor requires native jnetpcap libs which are platform-specific. Inside Docker, use the `linux` native libs. On Windows run locally or mount Windows-compatible native libs into container.
- Permissions & raw sockets: Live capture or packet injection requires elevated privileges (Admin / CAP_NET_RAW). For replay or live capture inside Docker you may need `--net=host` and `--cap-add=NET_ADMIN --cap-add=NET_RAW` (Linux only).
- Feature mismatch: If your trained models expect PCA-compressed features, place `scaler.pkl` and `pca.pkl` in `models/` so preprocessing will apply the same scaling and PCA used during training. If scaler expects feature names not present in flows, the code will fill missing numeric columns with zeros and warn.
- Scapy & sendpfast: For high-throughput replay on Windows, install Npcap and ensure scapy is installed. On Linux prefer `tcpreplay` for performance.

Model training notes
- This repo assumes you already have trained models saved (e.g., `random_forest_model.pkl`, `scaler.pkl`, `pca.pkl`, `label_encoder.pkl`) in the `models/` directory. If you need to retrain, use the notebooks and training scripts in `src/`.

Files you will interact with
- `models/` — put your trained artifacts here
- `input/` — place pcaps here (mounted into Docker or used by scripts)
- `output/` — flow CSVs and predictions will be written here

If you want me to:
- Add a `docker-compose.yml` to simplify running the detector + replay simulator.
- Add an entrypoint wrapper that chooses the correct script based on env var/argument.
- Create a minimal smoke-test pcap and a CI job that builds the Docker image and runs a quick smoke test.

License: check repository owner for license details.
