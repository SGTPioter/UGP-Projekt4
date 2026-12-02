"""Uruchom jako pierwszy. Bez treningu: podzial danych i podglad obrazow.

Zaleznosci wszystkich skryptow:
    python -m pip install tensorflow numpy matplotlib scikit-learn pillow
Zalecany interpreter: Python 3.11 lub 3.12.

Przyklad:
    python 01_sprawdz_dane.py --data "C:/dane/maps.tar.gz"
"""
import argparse
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import ustawienia as u
from ae_vae.dane import wczytaj_dane, zapisz_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=str(u.SCIEZKA_DANYCH))
    parser.add_argument('--side', choices=['right', 'left', 'full'], default='right')
    args = parser.parse_args()
    dane, opis = wczytaj_dane(args.data, u.ROZMIAR_OBRAZU, u.ZIARNO_PODZIALU,
                              u.UDZIAL_WALIDACJI, strona=args.side,
                              sposob_podzialu=u.SPOSOB_PODZIALU, test=u.UDZIAL_TESTU)
    from ae_vae.ocena import podglad_danych
    folder = u.KATALOG_WYNIKOW / 'podglad'
    podglad_danych(dane, folder)
    zapisz_json(folder / 'dane.json', opis)
    print(f"Zrodlo: {opis['source']}")
    for grupa, x in dane.items():
        print(f'{grupa}: {x.shape}, {x.dtype}, zakres {x.min():.3f} - {x.max():.3f}')
    print(f'Obejrzyj: {folder / "podglad_danych.png"}')
    print('Domyslnie w podgladzie maja byc mapy, a nie zdjecia lotnicze.')


if __name__ == '__main__':
    main()
