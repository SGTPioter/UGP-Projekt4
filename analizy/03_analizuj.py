"""Ponowna analiza konkretnego eksperymentu BEZ treningu.

    python 03_analizuj.py --run "C:/projekt/wyniki/eksperyment_..."
Po przeniesieniu danych mozna dodac --data "C:/nowe/miejsce/maps.tar.gz".
"""
import argparse
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

# Run dziala takze bez ustawiania katalogu roboczego w PyCharmie.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from ae_vae.eksperyment import wybierz_eksperyment, dane_eksperymentu
import ustawienia as u


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default=u.EKSPERYMENT_DO_ANALIZY,
                        help='Folder eksperymentu; domyslnie najnowszy kompletny')
    parser.add_argument('--data', default=None, help='Opcjonalna nowa lokalizacja tych samych danych')
    args = parser.parse_args()
    folder, config = wybierz_eksperyment(args.run)
    print(f'Analiza bez treningu: {folder}', flush=True)
    dane = dane_eksperymentu(config, args.data)
    from ae_vae.ocena import analizuj
    analizuj(dane, folder)


if __name__ == '__main__':
    main()
