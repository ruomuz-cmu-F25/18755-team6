"""Build the T-100 seat-capacity proxy used by the airline timetable study.

Input: BTS T-100 segment zips in data/raw/bts_2025_q2/t100/.
Output: data/processed/2025_q2/t100_route_capacity.csv with total seats,
departures performed and mean seats per departure for each directed route.
"""
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


def main() -> None:
    """Aggregate seats and departures per (ORIGIN, DEST); keep routes with departures > 0."""
    frames = []
    for path in sorted(Path('data/raw/bts_2025_q2/t100').glob('*.zip')):
        with ZipFile(path) as archive:
            csv = next(name for name in archive.namelist() if name.endswith('.csv') and name != 'Documentation.csv')
            with archive.open(csv) as handle:
                frames.append(pd.read_csv(handle, usecols=['ORIGIN', 'DEST', 'SEATS', 'DEPARTURES_PERFORMED']))
    data = pd.concat(frames, ignore_index=True)
    data['SEATS'] = pd.to_numeric(data['SEATS'], errors='coerce').fillna(0)
    data['DEPARTURES_PERFORMED'] = pd.to_numeric(data['DEPARTURES_PERFORMED'], errors='coerce').fillna(0)
    capacity = data.groupby(['ORIGIN', 'DEST'], as_index=False).agg(seats=('SEATS', 'sum'), departures_performed=('DEPARTURES_PERFORMED', 'sum'))
    capacity = capacity[capacity['departures_performed'] > 0]
    capacity['mean_seats_per_flight'] = capacity['seats'] / capacity['departures_performed']
    output = Path('data/processed/2025_q2/t100_route_capacity.csv')
    output.parent.mkdir(parents=True, exist_ok=True)
    capacity.to_csv(output, index=False)
    print(f'Wrote {len(capacity)} route capacities to {output}.')


if __name__ == '__main__':
    main()
