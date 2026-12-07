"""Create disjoint Q2 date splits from the downloaded BTS on-time archives."""
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


def main() -> None:
    """Split each month's dates into 18 train, 4 validation and 6 test dates.

    Over three months this gives 54/12/18 dates. The formal timetable study uses one
    validation date per month (3) and a fixed subset of 6 test dates
    (configs/conditional_recovery_v1.json).
    """
    dates: set[str] = set()
    for path in sorted(Path('data/raw/bts_2025_q2/ontime').glob('*.zip')):
        with ZipFile(path) as archive:
            csv = next(name for name in archive.namelist() if name.endswith('.csv'))
            with archive.open(csv) as handle:
                dates.update(pd.read_csv(handle, usecols=['FlightDate'])['FlightDate'].dropna().unique())
    ordered = sorted(dates)
    months = {month: [date for date in ordered if date.startswith(month)] for month in sorted({date[:7] for date in ordered})}
    if len(months) < 3 or any(len(month_dates) < 28 for month_dates in months.values()):
        raise RuntimeError('Insufficient distinct dates for the formal split.')
    result = {
        'train_dates': [date for month_dates in months.values() for date in month_dates[:18]],
        'validation_dates': [date for month_dates in months.values() for date in month_dates[18:22]],
        'test_dates': [date for month_dates in months.values() for date in month_dates[22:28]],
    }
    output = Path('data/processed/2025_q2/operational_date_split.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
