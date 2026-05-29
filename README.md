# 🌊 AquaSentinel: AI-Powered Predictive Water Intelligence

[![Vercel Deployable](https://img.shields.io/badge/Vercel-Deployable-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://vercel.com)
[![Hydro-Cinematic Tech](https://img.shields.io/badge/Design_System-Hydro--Cinematic_Tech-00d4e8?style=for-the-badge)](https://github.com)
[![FastAPI Backend](https://img.shields.io/badge/Backend-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)

**AquaSentinel** is an enterprise-grade, high-fidelity predictive water intelligence platform. Instead of reacting to costly bursts after they occur, AquaSentinel utilizes structure-borne ultrasonic flow nodes and acoustic transducers coupled with localized LSTM Autoencoder neural networks to predict pipe failures up to **30 days in advance**.

---

## 🏗️ System Architecture

AquaSentinel integrates edge hardware, machine learning inference, and high-stakes operational visualization into a unified intelligence ecosystem:

```mermaid
graph TD
    A[Ultrasonic Sensors & Acoustic Transducers] -->|10Hz Raw Telemetry| B[Local Edge Gateway]
    B -->|Multivariate TCP Stream| C[FastAPI Telemetry Backend]
    C -->|LSTM Autoencoder Inference| D[Predictive Failure Core]
    D -->|AI Scoring 0-100| E[Hydro-Cinematic Command UI]
    D -->|Forensic Log & Claims Evidence| F[Enterprise Property Managers]
    D -->|Acoustic Warning Logs| G[Field Maintenance Dispatch]
    style E fill:#030608,stroke:#00d4e8,stroke-width:2px;
    style D fill:#080c0f,stroke:#f59e0b,stroke-width:2px;
```

---

## 🎨 Interactive Storytelling UI Features

The AquaSentinel single-page web app is built with a premium, responsive **Hydro-Cinematic Tech** design language:

1. **🔊 Subsurface Acoustic Soundscape (Web Audio API)**
   - **Continuous Deep Drone**: Simulates the background auditory state of pressurized building riser structures using $48\text{Hz}$ sub-bass and $96\text{Hz}$ triangle waves.
   - **Randomized Sonar Pings**: Seamlessly schedules faint ultrasonic sensor pulses ($1200\text{Hz} - 1800\text{Hz}$) with custom exponential reverberant decay.
   - **Visual Wave Controller**: Active equalizer bar animations in the navbar indicate real-time audio connection status.

2. **🛡️ Secure Multivariate Command HUD Console Overlay**
   - **Interactive Live Scan**: A fullscreen viewport HUD showing rotating sonar coordinate matrices, scrolling sweep lasers, and interactive sensor nodes.
   - **Typewriter Console Terminal**: Simulates low-level system boots and outputs live anomaly tracking feeds.

3. **📜 The 36-Hour Anomaly Forensic Chronicle**
   - A step-by-step vertical scroll timeline walking through a real-world hairline joint fracture prediction and threat mitigation.
   - Incorporates step-specific glowing neon telemetry sparklines.

4. **🧮 Interactive ROI Engine & Active Pipe Canvas**
   - Live SVG pipe flow animation with reactive hover cards displaying flow, pressure, and acoustic frequencies.
   - High-fidelity ROI Calculator estimating annual water damage mitigation and premium reductions based on portfolio scale.

---

## 🚀 Deployment Guide

### Vercel Deployment (Frontend Web App)

The frontend is entirely self-contained and pre-configured for static deployment on **Vercel**:

1. **Prerequisites**: Ensure you have the [Vercel CLI](https://vercel.com/cli) installed:
   ```bash
   npm install -g vercel
   ```
2. **Deploy to Vercel**:
   Run the deployment command in the root folder:
   ```bash
   vercel
   ```
   To deploy directly to production:
   ```bash
   vercel --prod
   ```

#### How it is Configured:
- **`vercel.json`**: Implements Single Page Application (SPA) routing rewrites redirecting all traffic to `/index.html`, and secures the deployment using modern security HTTP headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `X-XSS-Protection: 1; mode=block`).

---

## 💻 Local Development

### 1. Run the Frontend Landing Page
To serve the static web app locally:
```bash
# Install dependencies (serve CLI helper)
npm install

# Run the development server
npm run dev
```
Open `http://localhost:3000` in your browser.

### 2. Run the FastAPI Telemetry Backend & Simulator
The repository contains a fully containerized Python/FastAPI backend simulating live pipe network sensors:

#### Running via Docker Compose (Recommended)
```bash
docker-compose up --build
```

#### Running Manually
1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the FastAPI application:
   ```bash
   uvicorn api_main:app --reload --port 8000
   ```
3. Run the telemetry simulator client:
   ```bash
   python simulator.py
   ```

---

## 📂 Repository File Structure

```text
├── index.html            # High-fidelity Hydro-Cinematic Frontend SPA
├── vercel.json           # Vercel Deployment SPA Configuration
├── package.json          # Frontend build scripts
├── api_main.py           # FastAPI Telemetry Backend Core
├── simulator.py          # Real-time multi-sensor Telemetry Simulator
├── anomaly_detector.py   # LSTM Autoencoder scoring inference engine
├── sensor_data.py        # Database/in-memory data layer for sensor feeds
├── settings.py           # Application configurations
├── requirements.txt      # Python Backend dependencies
└── docker-compose.yml    # FastAPI & simulator container orchestrator
```

---

## 📄 License

This project is licensed under the MIT License - see the [package.json](package.json) file for details.
