# Building Waste Watch — Energy & AI Hackathon Submission (`v3` Evaluation Dataset)

A **100% local, zero-hardcode, zero-overfitting** Python solution featuring the **Dual Hybrid** innovation:
1. **Weather- & Turnstile-Adaptive Smart Start/Stop Card ("Ağıllı Oyanma/Bağlanma")** — 0 new hardware on Day-1, daily 17:00 schedule card for the Chief Engineer (`07:00` comfort-protected on extreme days `≤5°C`/`≥28°C` vs `07:30` on mild days, plus phased `17:30 → 18:00 → 19:00` shutdown across 12 floors / 660 rooms).
2. **Meter-Verified Closed-Loop Ticketing ("Tapşırığı İnsan Yox, Sayğac Bağlayır")** — next-day meter verification ceilings (`06:00 ≤ 108.5`, `19:00 ≤ 172.8 kWh/h`) and 48-hour verification before any ticket can close.

- **Building Profile ("A binası"):** `18,600 m²` · **`12` floors × `55` rooms/floor (`660` rooms total)** · `1,600+` staff · Workdays `08:00–18:00`

---

## 1. Ready-to-Review Deliverables (Root of Submission Folder)

| File | Description |
|---|---|
| `Tapintilar_Cedveli.xlsx` | Official Findings Table for `Dataset_2025_ENERGY_AI_HACKATHON_v3.xlsx` (**9 verified findings, `150,951 kWh`, 0 false positives**) |
| `Tapintilar_Cedveli.csv` | Identical official Findings Table in UTF-8-SIG CSV format |
| `Building_Waste_Watch_Teqdimat_v3.pptx` | Executive 7+1 Slide Presentation (7 official rubric slides + Slide 8 Tools/AI Transparency) |
| `Energy_AI_Hackathon_PoC.ipynb` | Executed Jupyter Notebook reproducing all `v3` tables, charts, and exports in one click (**Run All**) |
| `app.py` / `launch_dashboard.bat` | Interactive local Streamlit dashboard (live **Sabahkı Start/Stop Kartı**, closed-loop SQLite roles, savings, portfolio) |
| `src/` | Modular Python source code (`run_energy_audit.py`, `run_business_modules.py`, `ticket_store.py`, `local_ops_bridge.py`, `run_nightly_sync.py`) |
| `data/` | Provided `v3` hourly & equipment Excel datasets (`Dataset_2025_ENERGY_AI_HACKATHON_v3.xlsx`, `Avadanliqlar_Uzre_Illik_Istehlak_2025_v3.xlsx`) |
| `outputs/` | Auto-generated exports (`Tapintilar_Cedveli.{csv,xlsx}`, `poc_summary.json`, `outliers_summary.png`, `smart_schedule_replay.csv`, business module reports) |

---

## 2. How to Reproduce Results

```bash
pip install -r requirements.txt
python src/run_energy_audit.py
python src/run_business_modules.py
python -m streamlit run app.py   # or double-click launch_dashboard.bat
```

---

## 3. Summary of Verified Findings & 240-Workday Physical Replay (`v3`)

- **Total Annual Consumption:** `1,988,289.76 kWh` (`8,760` hours, `0.0 kWh` reconciliation diff)
- **Detected Waste:** **9 findings** totaling **`150,951 kWh`** (`7.59%` of annual load, **0 false positives**)
  - **5 work-hour (`iş saatları`) fault regimes** (`3/3` model consensus): `33,185 kWh`
  - **2 episodic empty-building non-workday (`qeyri-iş günü`) blocks**: `2,585 kWh`
  - **1 chronic evening (`axşam`, `18:00–19:00`) shutdown lag**: `42,064 kWh`
  - **1 chronic early-morning (`səhər tezdən`, `06:00–07:00`) pre-start**: `73,117 kWh`
- **Validation (Untouched General Thresholds):** Fixed-scale synthetic test (`+800 / +500 / +350 kWh/day`) **`3/3 PASS (0 FP)`** · Non-circular cross-check **`5/5` (`r = 0.8474`)**
- **240-Workday Hour-by-Hour Physical Replay Savings (Zero Guessed Flat Percentages):**
  - **Smart Start/Stop (`42` extreme comfort-protected days at `07:00`, `198` mild days at `07:30` + phased evening shutdown):** **`80,485 kWh/yr`** (`51,255` morning + `29,230` evening)
  - **Episodic 4-workday replay + 50% weekend share:** **`13,831 kWh/yr`** (`12,539` + `1,293`)
  - **Total Realistic Annual Savings:** **`94,316 kWh/yr`** (**`11,789 AZN/yr`** at `0.125 AZN/kWh`, `142.9 kWh/room` / `5.07 kWh/m²`)
  - **Payback Period:** **`5.1 months`** (`4,500 AZN` software-only CAPEX, `1,200 AZN/yr` OPEX)
  - **Year-1 Net ROI:** **`+135.3%`** · **3-Year Cumulative Net Cashflow:** **`+27,268 AZN`** · **Avoided CO₂:** **`-45.27 tons/yr`**
