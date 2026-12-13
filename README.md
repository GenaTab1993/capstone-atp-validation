# Capstone System Integration & ATP Validation (Project 12)
**Ansys Zemax OpticStudio • LTspice Cosimulation • Raspberry Pi BME280 Telemetry • Python**

![Zemax OpticStudio](https://img.shields.io/badge/Ansys_Zemax-OpticStudio-blue.svg)
![LTspice](https://img.shields.io/badge/LTspice-SPICE_Cosimulation-orange.svg)
![Python](https://img.shields.io/badge/Python-3.8%2B-green.svg)
![Status](https://img.shields.io/badge/Status-Approved-brightgreen.svg)
[![DOI](https://zenodo.org/badge/github/1488822292.svg)](https://doi.org/10.5281/zenodo.24985505)

>  [**Latest Release**](https://github.com/GenaTab1993/capstone-atp-validation/releases/tag/v1.0.0)
---
A Python system-level model and Monte Carlo Acceptance Test Procedure (ATP) for a free-space optical communication link. The project validates end-to-end electrical and optical specifications across simulated builds before hardware assembly, evaluating key gates including ADC output voltage, encircled energy on the detector, and TIA −3 dB bandwidth.

![Project 12 Validation Dashboard](docs/Dashboard_Cf1.5.png)

---

## Key Findings

* **Overall Verdict:** The design achieves 100% yield in simulated ATP under baseline conditions.
* **Model Comparison:** Replacing a conservative single-pole textbook estimate with an empirically calibrated SPICE bandwidth model (`12.57–12.68 MHz`) refined bandwidth calculations and improved simulated ATP yield accuracy (`92.3% → 100%`).
* **Mechanical Alignment Budget:** Total pointing error per axis must remain within specified tolerances to maintain target yields above 95%, integrating data from Zemax Monte Carlo tolerancing trials.

---

## Where the Data Comes From

* **Measured on Hardware:** Ambient temperature and barometric pressure logged from a BME280 sensor on Raspberry Pi 3B+.
* **Simulated (Zemax & LTspice):** Encircled energy lookup tables, laser steady-state current, bias offsets, and focus/pointing error distributions from Monte Carlo trials.
* **Engineering Assumptions:** Standard component tolerances, slope efficiency, responsivity, and optical coupling factors.

---

## Related Repositories

* **Optical Tolerancing (Project 10):** [zemax-optical-tolerancing-monte-carlo](https://github.com/GenaTab1993/zemax-optical-tolerancing-monte-carlo)
* **Electro-Optical Circuit & Channel (Project 11):** [ltspice-electro-optical-transceiver](https://github.com/GenaTab1993/ltspice-electro-optical-transceiver)
* **Hardware Telemetry Baseline (Raspberry Pi):** [bme280-telemetry-validator](https://github.com/GenaTab1993/bme280-telemetry-validator)

For complete optical design reports, acceptance test procedure (ATP) logs, thermal wavefront analyses, and multi-system validation documentation across additional projects, view the full portfolio:

* **[Engineering Portfolio – Genady Tabachnik (Google Docs)](https://docs.google.com/document/d/1Tb6pgupiTu2QQavw6dolYQGQl6Y3FALmsouG02qJByU/edit?usp=drive_link)**
---

## Quick Start

Install dependencies and execute the validation and comparison scripts:

```bash
pip install -r requirements.txt
python -m capstone_atp.validator --data-dir data/inputs --out docs --seed 42
python -m capstone_atp.compare_designs docs
pytest -q
```

---

## Repository Structure

* `capstone_atp/` — Core simulation engine, ray tracer, and design comparison scripts.
* `data/inputs/` — Raw LTspice exports and Zemax Monte Carlo tolerancing tables.
* `docs/` — Generated ATP reports, summary dashboards, and portfolio summaries.
* `tests/` — Automated `pytest` verification suite.

---

## Known Limitations & Next Steps

* Results depend on simulated component and alignment tolerances until physical hardware characterization.
* The LT1818 TIA negative voltage output requires downstream inverting and protection stages for ADC compatibility.
* Fixed detector geometry and source parameters apply.

## Citation 

* **Academic Citation:** Click **"Cite this repository"** in the right sidebar (configured via [`CITATION.cff`](CITATION.cff)) or cite `DOI: 10.5281/zenodo.24985505`.


## License
This project is licensed under the Apache License 2.0.

