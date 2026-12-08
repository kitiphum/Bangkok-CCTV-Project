# Bangkok CCTV Image Analysis — 2190513 Data Science Project (2026/1)

Turns raw Bangkok Metropolitan Administration (BMA) CCTV frames into structured traffic data, joins it with weather, air quality, transit and district data collected from the web, analyses it, and presents the results in a Streamlit dashboard.

## Project structure

```text
.
├── run_pipeline.py                           # scraping -> data engineering -> data science -> outputs
├── dashboard_app.py                          # Streamlit dashboard (Components 3 and 4)
├── Bangkok_CCTV_Run_Checklist.ipynb          # one code cell per step + automatic ☑/☐ checks mapped to the rubric
├── Bangkok_CCTV_Analysis_Walkthrough.ipynb   # same pipeline, step by step, with explanations
├── tests/test_pipeline.py                    # unit tests (scraper parser, timestamps, quality rules, statistics)
├── requirements.txt
├── cctv_info.csv                             # from the course Drive folder (real camera names and coordinates)
├── cctv_images/                              # extracted cctv_images.zip from the course Drive folder
└── data/                                     # created by run_pipeline.py
    ├── external/                             # the 4 collected sources (each row tagged live / synthetic)
    ├── processed/                            # feature store, quality audits, clusters, anomalies, validation samples
    └── models/                               # trained model + analysis_summary.json
```

## How to run

```bash
pip install -r requirements.txt
```

**1. Check the image folder (seconds, no YOLO).** Prints how camera folders were matched to `cctv_info.csv` and whether capture times can be read from file names.

```bash
python run_pipeline.py --mode real --images-dir ./cctv_images --camera-info ./cctv_info.csv --inspect
```

**2. Run on the real images.** Needs internet for the 4 external sources. Detections are cached per camera, so an interrupted run resumes; add `--device 0` to use a GPU.

```bash
python run_pipeline.py --mode real --images-dir ./cctv_images --camera-info ./cctv_info.csv
```

**3. Validate the detector (about 30 minutes, recommended).** The run saves one annotated frame per camera in `data/processed/validation_samples`. Count the vehicles by eye, type the numbers into the `manual_*` columns of `data/processed/detection_validation_sample.csv`, and run step 2 again (it reuses the cache and finishes quickly). The dashboard then reports YOLO's error per vehicle class.

**4. Open the dashboard.**

```bash
streamlit run dashboard_app.py
```

**Rehearsal without images.** `python run_pipeline.py --mode demo` simulates detections so the code and dashboard can be tried. The simulator plants a rain effect and a daily cycle, so demo numbers are not findings. The dashboard shows a red banner in this mode.

**Tests.** `python -m pytest tests -q`

## Rubric mapping

| Requirement | Implementation |
|---|---|
| **Required task: additional data (separate from DE)** | 4 sources: (1) Open-Meteo Historical Weather API, (2) Open-Meteo Air Quality API, (3) OpenStreetMap Overpass API (rail stations, universities), (4) Wikipedia district table scraped with BeautifulSoup (population, centroids). The period requested is taken from the image timestamps. Each source records whether it was fetched live; in real mode the pipeline stops rather than substitute invented data. |
| **Component 1: Data Engineering** | OpenCV audit of every frame: drops corrupt, low-resolution, dark/blank, blurry, frozen-duplicate (byte-identical within a camera) and offline-placeholder (identical across cameras) frames; keeps and flags glare, low light and wet-road reflection. YOLOv8 counts per class. Cleans `cctv_info.csv` (placeholder names, coordinates outside Bangkok). PCE volume, camera-normalised Congestion Index, distance-to-transit and district features, cyclical time and strictly causal lag features. |
| **Component 2: Data Science** | Rain effect on congestion and motorcycle share tested on hour-of-day-adjusted residuals at hour level (Welch's t-test, 95% CI, Cohen's d); paired day/night detection-confidence test; traffic→PM2.5 lag correlation with and without the daily cycle; K-Means camera types with silhouette-based k; forecasting with a chronological split against persistence and seasonal baselines; Isolation Forest anomalies. |
| **Component 3: Visualization** | 5-tab Streamlit + Plotly dashboard: camera map, hour × weekday heatmap, rain analysis, PM2.5 lag chart, cluster profiles, per-camera anomaly timeline, what-if simulator, quality funnel. |
| **Component 4: Insights** | Written by the dashboard from the computed results, including effect sizes, uncertainty and a limitations list. |
| **Quality of the workflow (extra)** | Manual validation of YOLO counts, unit tests, per-source provenance, resumable processing. |
| **Gen AI disclosure (FAQ)** | Table in dashboard tab 5 (`GENAI_DISCLOSURE` in `tests/dashboard_app.py`). |

## Architecture

```mermaid
flowchart LR
    A["BMA CCTV images\n100 cameras, ~61k frames"] --> B["Component 1a\nOpenCV quality audit\n+ YOLOv8 counts (cached)"]
    I["cctv_info.csv\nreal names + coordinates"] --> C
    B -- "image period" --> W["Required task: 4 web sources\n1 Weather API  2 PM2.5 API\n3 OSM Overpass  4 Wikipedia (BS4)"]
    B --> C["Component 1b: feature store\nPCE, Congestion Index,\nspatial + time + lag features"]
    W --> C
    C --> D["Component 2: Data Science\nadjusted rain tests, PM2.5 lag,\nK-Means, forecasting, anomalies"]
    B --> V["Manual validation\nof YOLO counts"]
    V --> D
    D --> E["Component 3\nStreamlit dashboard"]
    D --> F["Component 4\nInsights + limitations"]
```

## Method notes (useful for the video)

- **Congestion Index** = PCE volume in the frame ÷ that camera's own 95th percentile × 100. It compares a road with itself, because cameras see different lengths of road.
- **Why the rain test is adjusted.** Rain falls mostly in the late afternoon, which is also the evening rush, so a raw rainy-vs-dry comparison mixes rain with time of day. Weather is also one city-wide value per hour, so 100 cameras in the same hour are not 100 independent samples. The test therefore uses residuals from each camera's usual dry-weather level for the hour, averaged per hour.
- **No leakage.** The 95th percentile and each camera's usual hourly profile are estimated on the first 80% of the period; the last 20% is the test window. Lag features are never filled with the value being predicted.
- **Anomalies.** Isolation Forest flags a fixed 2% by design, so the count is a setting. The ranking is the result.

## Limitations

- Weather and PM2.5 are single city-wide hourly series; rain in Bangkok is local.
- A frame is a snapshot: the index measures how full the camera view is, not speed or travel time.
- YOLOv8 is pretrained on COCO and not tuned to Bangkok (tuk-tuks, dense motorcycles, low-resolution night frames). The manual validation step measures this.
- Districts are assigned by nearest centroid, without boundary polygons.
- Several English names in `cctv_info.csv` belong to other junctions, so the Thai name is used for display.

## 15-minute video outline (Part 2, 5%)

1. **0:00–2:30 Data.** The BMA images and their problems (angles, glare, night, wet roads); the 4 extra sources and why each was added.
2. **2:30–5:30 Architecture and Component 1.** The diagram above; the quality funnel with real counts; YOLO counts; PCE and the Congestion Index; the manual validation result.
3. **5:30–9:00 Component 2.** The naive vs hour-adjusted rain result; PM2.5 lag chart; camera types; model vs baselines; top anomalies with their images.
4. **9:00–13:00 Live demo.** Filter by rain and weekday; open a camera timeline; use the what-if simulator.
5. **13:00–15:00 Insights, limitations, Gen AI disclosure.**

## Submission checklist (deadline Thu 10 Dec 2026)

- [ ] Pipeline run in `--mode real`; dashboard shows no red or yellow banner.
- [ ] `GENAI_DISCLOSURE` in `tests/dashboard_app.py` edited so it is true for the group.
- [ ] 15-minute video on YouTube (unlisted or public); link opens in a private browser window.
- [ ] Video link and short description posted in Discord `#project-showroom`.
- [ ] Source code + slides (PDF) in Google Drive with "Anyone with the link: Viewer".
- [ ] Drive link submitted on MyCourseVille.
