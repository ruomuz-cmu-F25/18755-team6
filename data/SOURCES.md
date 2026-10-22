# Raw data sources

Raw files in this directory are intentionally ignored by Git. Download date: 2026-10-20.

| Dataset | Local files | Purpose | Official source |
| --- | --- | --- | --- |
| BTS Reporting Carrier On-Time Performance, July 2026 | `raw/bts/On_Time_Reporting_Carrier_On_Time_Performance_2026_7.zip` | Primary Milestone 1 airline-route network | [BTS TranStats PREZIP directory](https://transtats.bts.gov/PREZIP/) |
| TfL Tube network metadata | `raw/tfl/tube_stops.json`, `tube_lines.json`, `tube_route_sequences/*.json` | Separate future extension; not included in current airline experiments | [TfL Unified API](https://api.tfl.gov.uk/) |
| UNCTAD Trade-and-Transport Dataset | Not downloaded in this environment | Future freight-network extension | [UNCTADstat data table](https://unctadstat.unctad.org/datacentre/dataviewer/US.TransportCosts) |

The BTS archive contains one CSV and its source readme. The current pipeline accepts either the BTS CSV directly or this archive, selecting the unique CSV inside it. TfL data is stored separately because its node and edge semantics differ from airline flights and should not be merged without a dedicated study design.

The UNCTAD table is publicly available as a tailored extraction or bulk file through the official data centre. On 2026-10-20, its download API returned HTTP 403 to this execution environment, so no unverified copy was saved. Download it manually from the linked table with **Download Bulk**, then place the file under `raw/unctad/`.
