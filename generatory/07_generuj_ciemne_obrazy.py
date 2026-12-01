"""Uruchom guzikiem Run: odtworz wszystkie ilustracje w ciemnym stylu.

Uzywa zapisanych modeli. Nie trenuje modeli i nie zmienia ich wag.
Etap 1 odtwarza analizy i PNG w folderze eksperymentu.
Etap 2 tworzy schemat, porownania wymiarow i zbiera obrazy do reports/ilustracje.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ustawienia as u
from ae_vae.eksperyment import wybierz_eksperyment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default=u.EKSPERYMENT_DO_ANALIZY)
    parser.add_argument('--data', default=None)
    parser.add_argument('--seed', type=int, default=u.ZIARNO_ILUSTRACJI)
    args = parser.parse_args()
    folder, config = wybierz_eksperyment(args.run)
    if args.seed not in config['seeds']:
        parser.error(f'Brak modeli dla seed={args.seed}. Dostepne: {config["seeds"]}')
    common = ['--run', str(folder)]
    if args.data:
        common += ['--data', args.data]
    print(f'Eksperyment: {folder}\nOdtwarzanie obrazow bez treningu.', flush=True)
    for label, script, extra in [
        ('1/2: wykresy i analiza zapisanych modeli', ROOT/'analizy'/'03_analizuj.py', []),
        ('2/2: ilustracje do raportu', ROOT/'generatory'/'06_generuj_ilustracje.py',
         ['--seed', str(args.seed)]),
    ]:
        print(f'\n{label}', flush=True)
        subprocess.run([sys.executable, '-u', str(script), *common, *extra],
                       cwd=ROOT, check=True)
    print(f'\nGOTOWE. Ciemne ilustracje: {u.KATALOG_ILUSTRACJI/folder.name}', flush=True)


if __name__ == '__main__':
    main()
