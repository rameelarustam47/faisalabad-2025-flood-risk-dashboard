# Faisalabad 2025 Flood Risk & Relative Depth Dashboard

A Google Earth Engine (GEE) dashboard developed to map the **2025 flood event in Faisalabad, Pakistan**, estimate spatial flood probability, and model a **relative flood-depth proxy** using Sentinel-1 SAR and terrain/environmental predictors.

## Project Overview

Flooding in Faisalabad can be difficult to assess spatially because floodwater may occur across agricultural land, built-up areas, drainage channels, and low-lying terrain.

This project combines **Sentinel-1 SAR flood detection** with terrain, land-cover, vegetation, and hydrological predictors to develop an interactive flood-risk assessment workflow.

The dashboard provides two main outputs:

1. **Flood probability** — produced using a Random Forest classification model.
2. **Relative depth proxy** — produced using a Random Forest regression model within the detected flooded area.

The outputs are intended for **relative spatial assessment and screening**, not as direct measurements of water depth in metres.

---

## Study Area

**Faisalabad District, Punjab, Pakistan**

The Faisalabad district boundary is loaded as a Google Earth Engine asset:

`projects/ee-usman47/assets/Faisalabad`

---

## Flood Event Period

The analysis compares Sentinel-1 observations from:

- **Pre-flood period:** 1 April 2025 – 25 June 2025
- **Flood period:** 10 July 2025 – 25 July 2025

The difference in Sentinel-1 VH backscatter is used to identify areas where radar backscatter decreased during the flood period.

---

## Data Sources

### Sentinel-1 SAR

**Dataset:** `COPERNICUS/S1_GRD`

Used for flood detection through VH backscatter.

The workflow applies:

- IW acquisition filtering
- VH polarization
- 30 m focal-median speckle smoothing
- Pre-flood median composite
- Flood-period minimum composite
- VH backscatter difference

### Sentinel-2

**Dataset:** `COPERNICUS/S2_SR_HARMONIZED`

Used to calculate:

- NDVI

Cloud masking is performed using the Sentinel-2 Scene Classification Layer (SCL).

### SRTM

**Dataset:** `USGS/SRTMGL1_003`

Used to derive:

- Slope
- Curvature

### MERIT Hydro

**Dataset:** `MERIT/Hydro/v1_0_1`

Used for:

- Height Above Nearest Drainage (HAND)
- Upstream drainage area
- Topographic Wetness Index (TWI)
- Sediment Transport Index (STI)

### ESA WorldCover

**Dataset:** `ESA/WorldCover/v200`

Used to:

- Identify permanent/baseline water
- Derive a land-cover based roughness parameter

### Global Surface Water

**Dataset:** `JRC/GSW1_4/GlobalSurfaceWater`

The water occurrence layer is used to identify areas with reliable historical water presence.

---

## Flood Detection Method

Flood candidates are identified from the change in Sentinel-1 VH backscatter:

```text
VH Drop = Flood-period VH − Pre-flood VH
