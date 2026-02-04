# Industrial Anomaly Detection System (PoC)

![Python](https://img.shields.io/badge/Python-3.9-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.68-green)
![Docker](https://img.shields.io/badge/Docker-Container-blue)
![Kubernetes](https://img.shields.io/badge/Kubernetes-Ready-blueviolet)

## Project Overview

Ez a projekt egy Deep Learning alapú vizuális minőségellenőrző rendszert valósít meg, amely képes automatikusan detektálni a gyártósoron lévő termékek (pl. palackok) hibáit. A rendszer felügyelet nélküli tanulást (Unsupervised Learning) használ, így csak a hibátlan termékek betanításával képes felismerni az ismeretlen anomáliákat.

A megoldás egy teljes End-to-End pipeline-t tartalmaz: az adatfeldolgozástól és modell tanítástól kezdve a Dockerizált REST API-n át a felhős (Azure) infrastruktúráig és monitorozásig.

## System Architecture

A rendszer fő komponensei:
1.  **AI Core:** Konvolúciós Autoencoder (CAE) a képrekonstrukcióhoz.
2.  **Business Logic:** Statikus hibatérkép (Mean Error Map) és dinamikus küszöbölés a zajszűréshez.
3.  **API Layer:** FastAPI alapú mikroszolgáltatás a valós idejű inferenciához.
4.  **Operations:** Docker konténerek, Kubernetes orkesztráció és Azure Infrastructure as Code (Bicep).
5.  **Monitoring:** Prometheus és Grafana a teljesítményméréshez.

## Technology Stack

* **Language:** Python 3.9
* **ML Framework:** TensorFlow / Keras
* **Backend:** FastAPI, Uvicorn
* **DevOps:** Docker, Kubernetes
* **Cloud:** Microsoft Azure (ACR, ACI)
* **IaC:** Azure Bicep
* **Observability:** Prometheus, Grafana, MLflow

## Installation and Setup

### 1. Local Environment (Docker Compose)
A teljes rendszer (API + Monitorozás) egyetlen paranccsal indítható fejlesztői környezetben:

```bash
docker-compose up --build -d
