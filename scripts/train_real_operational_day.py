"""Train/evaluate the operational policy on a bounded real BTS daily episode."""
from pathlib import Path
from zipfile import ZipFile
import json
import argparse

import numpy as np
import pandas as pd

from transnet.operational_resilience import Flight, LocalLinearQStudent, PassengerRequest, SequentialFlightReroutingEnv, apply_airport_failure, solve_global_teacher


DATE = '2025-04-01'
MAX_AIRPORTS = 12
MAX_REQUESTS = 30


def minutes(value: object) -> int | None:
    if pd.isna(value): return None
    clock = int(value)
    hour, minute = divmod(clock, 100)
    if hour >= 24 or minute >= 60: return None
    return hour * 60 + minute


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--failed-airport', default=None, help='Legacy single-scenario override.')
    parser.add_argument('--train-airports', default='ORD,DFW,DEN')
    parser.add_argument('--eval-airport', default='ATL')
    parser.add_argument('--episodes', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', default='outputs/tables/real_day_operational_training.json')
    parser.add_argument('--date', default=DATE)
    args = parser.parse_args()
    capacity = pd.read_csv('data/processed/2025_q2/t100_route_capacity.csv')
    ontime_zip = Path('data/raw/bts_2025_q2/ontime/On_Time_Reporting_Carrier_On_Time_Performance_2025_4.zip')
    columns = ['FlightDate','Origin','Dest','CRSDepTime','CRSArrTime','Tail_Number','Cancelled','Diverted','Flight_Number_Reporting_Airline','Reporting_Airline']
    with ZipFile(ontime_zip) as archive:
        csv = next(name for name in archive.namelist() if name.endswith('.csv'))
        with archive.open(csv) as handle:
            schedule = pd.read_csv(handle, usecols=columns, low_memory=False)
    selected_date = args.date
    schedule = schedule[(schedule.FlightDate == selected_date) & (schedule.Cancelled.fillna(0).eq(0)) & (schedule.Diverted.fillna(0).eq(0))]
    airport_rank = schedule.Origin.value_counts().head(MAX_AIRPORTS).index
    schedule = schedule[schedule.Origin.isin(airport_rank) & schedule.Dest.isin(airport_rank)].merge(capacity[['ORIGIN','DEST','mean_seats_per_flight']], left_on=['Origin','Dest'], right_on=['ORIGIN','DEST'], how='inner')
    schedule['dep'] = schedule.CRSDepTime.map(minutes); schedule['arr'] = schedule.CRSArrTime.map(minutes)
    schedule = schedule.dropna(subset=['dep','arr'])
    schedule.loc[schedule.arr < schedule.dep, 'arr'] += 24 * 60
    flights = [Flight(f'{row.Reporting_Airline}-{row.Flight_Number_Reporting_Airline}-{index}', row.Origin, row.Dest, int(row.dep), int(row.arr), max(1, int(round(row.mean_seats_per_flight))), None if pd.isna(row.Tail_Number) else str(row.Tail_Number)) for index, row in schedule.reset_index(drop=True).iterrows()]
    base_flights = flights
    demand_zip = Path('data/raw/bts_2025_q2/db1b/Origin_and_Destination_Survey_DB1BMarket_2025_2.zip')
    with ZipFile(demand_zip) as archive:
        csv = next(name for name in archive.namelist() if name.endswith('.csv'))
        with archive.open(csv) as handle:
            demand = pd.read_csv(handle, usecols=['Origin','Dest','Passengers','MktCoupons'])
    demand = demand[demand.MktCoupons.eq(1)].groupby(['Origin','Dest'], as_index=False).Passengers.sum()
    departures = schedule.groupby(['Origin','Dest'])['dep'].apply(list).to_dict()
    demand = demand[demand.apply(lambda row: (row.Origin, row.Dest) in departures, axis=1)].nlargest(MAX_REQUESTS, 'Passengers')
    requests = [PassengerRequest(f'request-{index}', row.Origin, row.Dest, min(departures[(row.Origin,row.Dest)])) for index, row in demand.reset_index(drop=True).iterrows()]
    train_airports = [args.failed_airport] if args.failed_airport else [airport for airport in args.train_airports.split(',') if airport]
    student = LocalLinearQStudent(seed=args.seed)
    for airport in train_airports:
        training_flights = apply_airport_failure(base_flights, {airport})
        student.train(SequentialFlightReroutingEnv(training_flights, requests), episodes=max(1, args.episodes // len(train_airports)))
    eval_flights = apply_airport_failure(base_flights, {args.eval_airport})
    teacher = solve_global_teacher(eval_flights, requests, max_legs=2)
    reward = student.evaluate(SequentialFlightReroutingEnv(eval_flights, requests))
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'date':selected_date,'seed':args.seed,'episodes':args.episodes,'training_failed_airports':train_airports,'held_out_eval_airport':args.eval_airport,'flights':len(eval_flights),'cancelled_flights':sum(f.cancelled for f in eval_flights),'requests':len(requests),'teacher_optimal':teacher.is_optimal,'teacher_objective':teacher.objective_value,'student_reward':reward,'student_teacher_ratio':reward / teacher.objective_value if teacher.objective_value else 0,'capacity_source':'BTS T-100 2025 Q2 route-average seats','demand_source':'DB1B 2025 Q2 direct-itinerary market ranking; departure time sampled from daily schedule','limitation':'bounded preliminary daily episode; held-out airport not held-out network/date'}, indent=2), encoding='utf-8')
    print(output.read_text(encoding='utf-8'))


if __name__ == '__main__': main()
