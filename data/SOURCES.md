# Raw data sources

Raw files in this directory are intentionally ignored by Git. Original download date: 2026-10-20; re-downloaded and extended on 2026-11-26.

| Dataset | Local files | Purpose | Official source |
| --- | --- | --- | --- |
| BTS Reporting Carrier On-Time Performance, July 2026 | `raw/bts/On_Time_Reporting_Carrier_On_Time_Performance_2026_7.zip` | Milestone 1 structural airline-route network | [BTS TranStats PREZIP directory](https://transtats.bts.gov/PREZIP/) |
| BTS On-Time Performance, April-June 2025 | `raw/bts_2025_q2/ontime/On_Time_Reporting_Carrier_On_Time_Performance_2025_{4,5,6}.zip` | Flight-level operational episodes; route block time and delay | [BTS TranStats PREZIP directory](https://transtats.bts.gov/PREZIP/) |
| BTS DB1B Market, 2025 Q2 | `raw/bts_2025_q2/db1b/Origin_and_Destination_Survey_DB1BMarket_2025_2.zip` | 10% ticket-sample OD demand | [BTS TranStats PREZIP directory](https://transtats.bts.gov/PREZIP/) |
| BTS T-100 Domestic Segment (U.S. Carriers), April-June 2025 | `raw/bts_2025_q2/t100/T_T100_SEGMENT_ALL_CARRIER_2025_{4,5,6}.zip` | Route seats (capacity) and passengers (load) | [TranStats T-100 Segment download form](https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FIM&QO_fu146_anzr=Nv4%20Pn44vr45) |
| TfL Tube network metadata | `raw/tfl/tube_stops.json`, `tube_lines.json`, `tube_route_sequences/*.json` | Station names for timetable matching | [TfL Unified API](https://api.tfl.gov.uk/) |
| TfL timetables | `raw/tfl/timetables/{line}_{stop}.json` | Scheduled run time between stations | [TfL Unified API](https://api.tfl.gov.uk/) `/Line/{id}/Timetable/{stop}` |
| TfL NUMBAT 2025, Tue-Thu | `raw/tfl/numbat/NBT25TWT_Outputs.xlsx` | Link loads and train frequencies (AM peak) | [TfL crowding data](https://crowding.data.tfl.gov.uk/) `NUMBAT/NUMBAT 2025/` |
| UNCTAD Trade-and-Transport (regional summary) | `raw/unctad/US.TransportCosts_20261126_150317.csv` | Not usable as a network (see below) | [UNCTADstat data table](https://unctadstat.unctad.org/datacentre/dataviewer/US.TransportCosts) |

Notes:

- The T-100 form must be submitted from TranStats (fields ORIGIN, DEST, SEATS, PASSENGERS, DEPARTURES_PERFORMED, YEAR, MONTH; one month per file). BTS returns the domestic U.S.-carrier table even though the files are named `ALL_CARRIER`; this matches the on-time data, which also covers only domestic U.S. carriers. Each zip also contains a `Documentation.csv`.
- NUMBAT is keyed by station code (ASC), so interchanges share a node. It publishes no train capacity; `scripts/build_tfl_domain.py` therefore measures crowding relative to the most crowded link.
- The UNCTAD export above has only a `Destination_Label` column (regions and country groups) with yearly freight rates, so it has no origin-destination lanes. For the freight network, export a bilateral extraction (origin country x destination country, with freight rate and traded quantity) from the same table, place it in `raw/unctad/`, and run `scripts/build_freight_edges.py` with its column names.
