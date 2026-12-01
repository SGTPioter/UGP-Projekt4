"""Ponowna analiza konkretnego eksperymentu BEZ treningu.

    python 03_analizuj.py --run "C:/projekt/wyniki/eksperyment_..."
Po przeniesieniu danych mozna dodac --data "C:/nowe/miejsce/maps.tar.gz".
"""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

from dane import wczytaj_dane


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, help='Folder konkretnego eksperymentu')
    parser.add_argument('--data', default=None, help='Opcjonalna nowa lokalizacja tych samych danych')
    args = parser.parse_args()
    folder = Path(args.run).resolve()
    config = json.loads((folder / 'eksperyment.json').read_text(encoding='utf-8'))
    opis = config['data']
    dane, nowy_opis = wczytaj_dane(args.data or opis['source'], opis['image_size'],
                                   opis['split_seed'], opis['validation_fraction'],
                                   opis['limit'], opis['side'])
    if nowy_opis['sha256_preprocessed'] != opis['sha256_preprocessed']:
        raise ValueError('Dane lub podzial roznia sie od treningu. Przerwano analize.')
    from analiza import analizuj
    analizuj(dane, folder)


if __name__ == '__main__':
    main()
