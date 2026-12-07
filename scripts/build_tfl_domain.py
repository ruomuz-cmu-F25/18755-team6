"""Convert TfL Tube route sequences into a normalized domain edge table."""
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    """Read TfL route-sequence JSON and write data/processed/tfl/tube_edges.csv.

    Consecutive stops on each line become directed sections. One row is kept per
    (line, origin, destination); the graph loader later merges sections shared by
    several lines (754 rows -> 624 unique directed sections, 272 stations).
    Capacity/load/delay columns are neutral placeholders: TfL provides no load data.
    """
    rows = []
    for path in Path('data/raw/tfl/tube_route_sequences').glob('*.json'):
        payload = json.loads(path.read_text(encoding='utf-8'))
        for sequence in payload['stopPointSequences']:
            stops = sequence.get('stopPoint', [])
            for source, target in zip(stops, stops[1:]):
                rows.append({'domain':'tfl_tube','line_id':payload['lineId'],'origin':source['id'],'destination':target['id'],'origin_name':source['name'],'destination_name':target['name'],'remaining_capacity_ratio':1.0,'load_ratio':0.0,'normalized_delay':0.0,'normalized_cost':1.0,'available':True})
    edges = pd.DataFrame(rows).drop_duplicates(['line_id','origin','destination'])
    output = Path('data/processed/tfl/tube_edges.csv'); output.parent.mkdir(parents=True, exist_ok=True); edges.to_csv(output,index=False)
    print(f'Wrote {len(edges)} TfL directed edges to {output}.')


if __name__ == '__main__': main()
