"""Run w PyCharmie: schemat i porownanie wymiarow, bez ponownego treningu.

Wyniki: reports/ilustracje/<nazwa eksperymentu>/.
Bez argumentow wybiera najnowszy kompletny eksperyment.
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import ustawienia as u
from ae_vae.eksperyment import wybierz_eksperyment, dane_eksperymentu
from ae_vae.dane import zapisz_json
from generatory.ilustracje import schemat, porownanie_wymiarow, zbierz_gotowe_obrazy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default=u.EKSPERYMENT_DO_ANALIZY)
    parser.add_argument('--data',default=None)
    parser.add_argument('--seed',type=int,default=u.ZIARNO_ILUSTRACJI)
    parser.add_argument('--output',default=None)
    args = parser.parse_args()
    folder,config = wybierz_eksperyment(args.run)
    dane = dane_eksperymentu(config,args.data)
    if args.seed not in config['seeds']:
        parser.error(f'Brak modeli dla seed={args.seed}. Dostepne: {config["seeds"]}')
    out = Path(args.output).resolve() if args.output else u.KATALOG_ILUSTRACJI/folder.name
    out.mkdir(parents=True,exist_ok=True)
    print(f'Eksperyment: {folder}\nIlustracje: {out}\nBez treningu modeli.',flush=True)
    schemat(out,config['data']['image_size'],config['latent_dims'])
    manifest = porownanie_wymiarow(folder,config,dane,out,args.seed,
                                  u.LICZBA_MAP_ILUSTRACJI,u.INDEKSY_MAP_ILUSTRACJI)
    manifest['copied_images'] = zbierz_gotowe_obrazy(folder,config,out,args.seed)
    zapisz_json(out/'opis_ilustracji.json',manifest)
    if len(manifest['copied_images']) < 3:
        print('Nie wszystkie gotowe wykresy byly dostepne. Mozesz je odtworzyc przez analizy/03_analizuj.py.')
    print(f'\nGotowe: {out}\nOtworz schemat_ae_vae.png, '
          f'rekonstrukcje_wymiary_AE_seed{args.seed}.png i rekonstrukcje_wymiary_VAE_seed{args.seed}.png.')


if __name__ == '__main__':
    main()
