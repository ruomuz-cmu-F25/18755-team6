"""Legacy milestone runner: train the linear local Q student on BTS daily timetables.

Superseded by run_conditional_recovery.py for the final timetable results.
"""
import argparse
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from transnet.formal_training import CheckpointedTrainer, load_operational_split
from transnet.operational_resilience import Flight, LocalLinearQStudent, PassengerRequest, SequentialFlightReroutingEnv, apply_airport_failure


def _minutes(value):
    """Convert an HHMM BTS time to minutes after midnight; None if missing or invalid."""
    if pd.isna(value): return None
    value = int(value); hour, minute = divmod(value, 100)
    return hour * 60 + minute if hour < 24 and minute < 60 else None


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--episodes', type=int, default=100); parser.add_argument('--evaluation-interval', type=int, default=25); parser.add_argument('--output-dir', default='outputs/formal_training'); args = parser.parse_args()
    capacity = pd.read_csv('data/processed/2025_q2/t100_route_capacity.csv')[['ORIGIN','DEST','mean_seats_per_flight']]
    with ZipFile('data/raw/bts_2025_q2/ontime/On_Time_Reporting_Carrier_On_Time_Performance_2025_4.zip') as archive:
        with archive.open(next(name for name in archive.namelist() if name.endswith('.csv'))) as handle:
            schedule = pd.read_csv(handle, usecols=['FlightDate','Origin','Dest','CRSDepTime','CRSArrTime','Cancelled','Diverted','Tail_Number','Reporting_Airline','Flight_Number_Reporting_Airline'])
    schedule = schedule[(schedule.Cancelled.fillna(0).eq(0)) & (schedule.Diverted.fillna(0).eq(0))].merge(capacity, left_on=['Origin','Dest'], right_on=['ORIGIN','DEST'])
    with ZipFile('data/raw/bts_2025_q2/db1b/Origin_and_Destination_Survey_DB1BMarket_2025_2.zip') as archive:
        with archive.open(next(name for name in archive.namelist() if name.endswith('.csv'))) as handle:
            demand = pd.read_csv(handle, usecols=['Origin','Dest','Passengers','MktCoupons'])
    demand = demand[demand.MktCoupons.eq(1)].groupby(['Origin','Dest'], as_index=False).Passengers.sum()
    def factory(date, rng, mode):
        day = schedule[schedule.FlightDate.eq(date)].copy(); hubs = day.Origin.value_counts().head(12).index; day = day[day.Origin.isin(hubs) & day.Dest.isin(hubs)]; day['dep']=day.CRSDepTime.map(_minutes); day['arr']=day.CRSArrTime.map(_minutes); day=day.dropna(subset=['dep','arr']); day.loc[day.arr < day.dep,'arr'] += 1440
        flights=[Flight(f'f{i}',r.Origin,r.Dest,int(r.dep),int(r.arr),max(1,round(r.mean_seats_per_flight)),None if pd.isna(r.Tail_Number) else str(r.Tail_Number)) for i,r in day.reset_index(drop=True).iterrows()]
        failed = str(rng.choice(list(hubs))) if len(hubs) else ''
        flights=apply_airport_failure(flights,{failed}); departures=day.groupby(['Origin','Dest']).dep.min().to_dict(); markets=demand[demand.apply(lambda r:(r.Origin,r.Dest) in departures,axis=1)].nlargest(30,'Passengers'); requests=[PassengerRequest(f'{date}-{i}',r.Origin,r.Dest,int(departures[(r.Origin,r.Dest)])) for i,r in markets.reset_index(drop=True).iterrows()]
        return SequentialFlightReroutingEnv(flights,requests)
    trainer=CheckpointedTrainer(LocalLinearQStudent(seed=42),load_operational_split(),factory,args.output_dir); trainer.train(args.episodes,args.evaluation_interval); print({'test_reward':trainer.evaluate_test()})
if __name__ == '__main__': main()
