# Raw data sources

Raw files in this directory are intentionally ignored by Git. Download date: 2026-10-20.

| Dataset | Local files | Purpose | Official source |
| --- | --- | --- | --- |
| BTS Reporting Carrier On-Time Performance, July 2026 | `raw/bts/On_Time_Reporting_Carrier_On_Time_Performance_2026_7.zip` | Primary Milestone 1 airline-route network | [BTS TranStats PREZIP directory](https://transtats.bts.gov/PREZIP/) |
| TfL Tube network metadata | `raw/tfl/tube_stops.json`, `tube_lines.json`, `tube_route_sequences/*.json` | Separate future extension; not included in current airline experiments | [TfL Unified API](https://api.tfl.gov.uk/) |
| UNCTAD Trade-and-Transport Dataset | Not downloaded in this environment | Future freight-network extension | [UNCTADstat data table](https://unctadstat.unctad.org/datacentre/dataviewer/US.TransportCosts) |

The BTS archive contains one CSV and its source readme. The current pipeline accepts either the BTS CSV directly or this archive, selecting the unique CSV inside it. TfL data is stored separately because its node and edge semantics differ from airline flights and should not be merged without a dedicated study design.

The UNCTAD table is publicly available as a tailored extraction or bulk file through the official data centre. On 2026-10-20, its download API returned HTTP 403 to this execution environment, so no unverified copy was saved. Download it manually from the linked table with **Download Bulk**, then place the file under `raw/unctad/`.

## Freight alternative downloaded on 2026-11-28

The originally proposed UNCTAD `US.TransportCosts` download still returned HTTP 403. It has NOT been downloaded. A different, author-published port/link network was downloaded to support a possible freight topology study:

- Dataset: GLSN 2018, accompanying Xu et al., *Assessing the efficiency and vulnerability of global liner shipping network* (online 2023), https://doi.org/10.1111/glob.12445.
- Author repository: https://github.com/Network-Maritime-Complexity/GLSN-efficiency-vulnerability.
- Local directory: `raw/freight_glsn_2018/`.
- Original files: `Edge 2018_with great circle distance (GC) and weight.xlsx` and `port 2018.xlsx`; author README and LICENSE are included.
- Verified: 887 ports, 28,104 ordered edge records representing 14,052 undirected links; each reverse pair has identical attributes; one connected component; no missing edge cells, self-loops, duplicate ordered pairs or unknown endpoints.
- `download_manifest.json` records the pinned repository commit, URLs, byte sizes and SHA-256 checksums. `validation.json` records the file checks.
- This is NOT the UNCTAD Trade-and-Transport table or the proprietary raw Alphaliner service records. Preserve the paper's link definition: do not assume every link is an immediate consecutive-port voyage until verified. The source weight is not a measurement of current spare capacity, delay or disrupted-network load.
- The incoming frozen-transfer stage is now complete: 52 conditions and 2,132 policy evaluations. Freight-source training is running; reverse transfer and shared-capacity validation remain pending.
- `download_manifest.json`, validation notes, the author README and license are included with the code. Restore the original workbooks with `python scripts/download_freight_data.py`; verify without downloading with `--check-only`.
