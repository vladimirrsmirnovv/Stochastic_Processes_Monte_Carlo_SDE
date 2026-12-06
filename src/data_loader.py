import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
PROCESSED = ROOT / 'data/processed'
START, END = '2018-04-03', '2021-12-10'


def download(url, filename):
    path = RAW / filename
    if not path.exists():
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path.read_bytes()


def numeric(value):
    return float(
        str(value).replace('\xa0', '').replace(' ', '').replace(',', '.')
    )


def load_ruonia():
    rows = []
    for year in range(2018, 2022):
        start = max(pd.Timestamp(START), pd.Timestamp(year, 1, 1))
        end = min(pd.Timestamp(END), pd.Timestamp(year, 12, 31))
        url = (
            'https://www.cbr.ru/hd_base/ruonia/dynamics/'
            f'?UniDbQuery.Posted=True&UniDbQuery.From={start:%d.%m.%Y}'
            f'&UniDbQuery.To={end:%d.%m.%Y}'
        )
        soup = BeautifulSoup(
            download(url, f'ruonia_{year}.html'), 'html.parser'
        )
        for row in soup.select('table tr'):
            cells = [
                cell.get_text(' ', strip=True) for cell in row.select('td')
            ]
            if cells:
                rows.append(dict(
                    date=pd.to_datetime(cells[0], format='%d.%m.%Y'),
                    value=numeric(cells[1]) / 100,
                    publication_date=pd.to_datetime(
                        cells[-1], format='%d.%m.%Y'
                    ),
                ))
    return pd.DataFrame(rows)


def load_us_rate(name):
    kind = 'secured' if name == 'SOFR' else 'unsecured'
    url = (
        f'https://markets.newyorkfed.org/api/rates/{kind}/'
        f'{name.lower()}/search.json?startDate={START}&endDate={END}'
    )
    data = json.loads(download(url, name.lower() + '.json'))['refRates']
    frame = pd.DataFrame(data).rename(
        columns={'effectiveDate': 'date', 'percentRate': 'value'}
    )
    frame = frame[['date', 'value']]
    frame['date'] = pd.to_datetime(frame.date)
    frame['value'] = pd.to_numeric(frame.value) / 100
    frame = frame.sort_values('date')
    # Следующий день соответствующего рынка служит датой публикации.
    frame['publication_date'] = frame.date.shift(-1)
    return frame


def load_cbr_fx():
    url = (
        'https://www.cbr.ru/scripts/XML_dynamic.asp?date_req1=03/04/2018'
        '&date_req2=10/12/2021&VAL_NM_RQ=R01235'
    )
    records = ET.fromstring(download(url, 'usdrub_cbr.xml'))
    return pd.DataFrame([
        dict(
            date=pd.to_datetime(row.attrib['Date'], format='%d.%m.%Y'),
            value=(
                numeric(row.findtext('Value'))
                / numeric(row.findtext('Nominal'))
            ),
        )
        for row in records
    ])


def load_series():
    series = {}
    for name in ['ruonia', 'sofr', 'usdrub_cbr']:
        frame = pd.read_csv(
            PROCESSED / f'{name}.csv', parse_dates=['date']
        )
        if name == 'usdrub_cbr':
            frame['date'] = frame.date - pd.Timedelta(days=1)
        frame = frame[frame.date >= pd.Timestamp(START)]
        series[name] = frame.set_index('date').value
    return series


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    frames = {
        'ruonia': load_ruonia(), 'sofr': load_us_rate('SOFR'),
        'usdrub_cbr': load_cbr_fx(),
    }
    for name, frame in frames.items():
        frame = frame.sort_values('date')
        if frame.date.duplicated().any() or frame.value.isna().any():
            raise ValueError(f'{name}: повторные даты или пустые значения')
        if 'publication_date' in frame:
            frame = frame[
                frame.publication_date.notna()
                & (frame.publication_date <= pd.Timestamp(END))
            ]
        else:
            frame = frame[frame.date <= pd.Timestamp(END)]
        frame.to_csv(PROCESSED / f'{name}.csv', index=False)


if __name__ == '__main__':
    main()
