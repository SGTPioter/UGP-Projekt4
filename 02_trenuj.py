"""Finalny trening AE/VAE i analiza. Run po zakonczonym etapie 05.

Bez argumentow: ustawienia z ustawienia.py.
Szybki test instalacji (wyniki nie nadaja sie do sprawozdania):
    python 02_trenuj.py --epochs 1 --dims 2 --limit 16 --batch-size 4
"""
import argparse
import hashlib
import json
from datetime import datetime
import os
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import tensorflow as tf

import ustawienia as u
from ae_vae.dane import wczytaj_dane, zapisz_json
from ae_vae.ocena import analizuj, podglad_danych
from ae_vae.trening import trenuj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=str(u.SCIEZKA_DANYCH))
    parser.add_argument('--side', choices=['right', 'left', 'full'], default='right')
    parser.add_argument('--epochs', type=int, default=u.EPOKI)
    parser.add_argument('--dims', type=int, nargs='+', default=u.WYMIARY_UKRYTE)
    parser.add_argument('--seeds', type=int, nargs='+', default=u.ZIARNA_TRENINGU)
    parser.add_argument('--batch-size', type=int, default=u.BATCH_SIZE)
    parser.add_argument('--image-size', type=int, default=None)
    parser.add_argument('--edge-weight', type=float, default=None)
    parser.add_argument('--selection', default=str(u.PLIK_WYBORU))
    parser.add_argument('--beta', type=float, default=u.BETA_KL)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--output', default=str(u.KATALOG_WYNIKOW))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or min(args.dims) < 2:
        parser.error('Epoki i batch musza byc dodatnie, wymiary >= 2.')
    if args.beta <= 0 or not np.isfinite(args.beta):
        parser.error('Beta musi byc dodatnia i skonczona.')
    if len(set(args.dims)) != len(args.dims) or len(set(args.seeds)) != len(args.seeds):
        parser.error('Nie powtarzaj wymiarow ani ziaren.')
    wybor = None
    if args.limit is None:
        plik_wyboru = Path(args.selection)
        if not plik_wyboru.is_file():
            parser.error('Najpierw uruchom guzikiem diagnostyka/05_dobierz_konfiguracje.py. '
                         'Wczesniej mozesz uruchomic diagnostyka/04_diagnostyka.py.')
        wybor = json.loads(plik_wyboru.read_text(encoding='utf-8'))
        if wybor.get('smoke_test') or wybor.get('architecture') != 'conv_v2':
            parser.error('Nieprawidlowa konfiguracja. Uruchom ponownie diagnostyka/05_dobierz_konfiguracje.py.')
        wybrane_dane = wybor['data']
        if (wybrane_dane.get('split_strategy') != u.SPOSOB_PODZIALU or
                wybrane_dane.get('validation_fraction') != u.UDZIAL_WALIDACJI or
                wybrane_dane.get('test_fraction') != u.UDZIAL_TESTU or
                wybrane_dane.get('split_seed') != u.ZIARNO_PODZIALU):
            parser.error('Dobor konfiguracji pochodzi z innego podzialu danych. '
                         'Dla podzialu 70/15/15 uruchom najpierw diagnostyka/05_dobierz_konfiguracje.py.')
        if (wybor.get('learning_rate') != u.LEARNING_RATE or
                wybor.get('loss_scale') != u.SKALA_STRATY or
                wybor.get('batch_size') != args.batch_size):
            parser.error('Zmieniono ustawienia od doboru konfiguracji. Powtorz etap 05.')
        if (args.image_size not in (None, wybor['image_size']) or
                args.edge_weight not in (None, wybor['edge_weight']) or args.side != wybor['data']['side']):
            parser.error('Finalny eksperyment musi korzystac z konfiguracji wybranej na walidacji.')
    args.image_size = (wybor['image_size'] if wybor else args.image_size or u.ROZMIAR_OBRAZU)
    edge_weight = (wybor['edge_weight'] if wybor else
                   u.WAGA_KRAWEDZI if args.edge_weight is None else args.edge_weight)
    if edge_weight < 0 or not np.isfinite(edge_weight):
        parser.error('Waga krawedzi musi byc nieujemna i skonczona.')
    dane, opis = wczytaj_dane(args.data, args.image_size, u.ZIARNO_PODZIALU,
                              u.UDZIAL_WALIDACJI, args.limit, args.side,
                              sposob_podzialu=u.SPOSOB_PODZIALU, test=u.UDZIAL_TESTU)
    if wybor:
        # Skrot tych samych obrazow train+validation, bez dolaczania testu.
        skrot = hashlib.sha256()
        for grupa in ('train', 'validation'):
            for nazwa, obraz in zip(opis['files'][grupa], dane[grupa]):
                skrot.update(grupa.encode())
                skrot.update(nazwa.replace('\\', '/').encode())
                skrot.update(np.rint(obraz * 255).astype('uint8').tobytes())
        if skrot.hexdigest() != wybor['data']['sha256_preprocessed']:
            parser.error('Dane lub podzial zmienily sie od doboru. Uruchom ponownie etap 05.')
    folder = Path(args.output).resolve() / datetime.now().strftime('eksperyment_%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    config = {
        'data': opis, 'latent_dims': sorted(args.dims), 'seeds': args.seeds,
        'epochs': args.epochs, 'batch_size': args.batch_size,
        'learning_rate': u.LEARNING_RATE, 'beta': args.beta,
        'patience': u.CIERPLIWOSC, 'tensorflow': tf.__version__,
        'numpy': np.__version__, 'smoke_test': args.limit is not None,
        'architecture': 'conv_v2', 'edge_weight': edge_weight,
        'loss_scale': u.SKALA_STRATY, 'selection': wybor,
    }
    zapisz_json(folder / 'eksperyment.json', config)
    podglad_danych(dane, folder)
    print(f'Wyniki: {folder}', flush=True)
    print(f"Liczby obrazow: {opis['counts']}", flush=True)
    print(f'Konfiguracja: {args.image_size}x{args.image_size}, '
          f'waga krawedzi={edge_weight}, ziarna={args.seeds}', flush=True)
    print(f'Urzadzenia GPU: {tf.config.list_physical_devices("GPU")}', flush=True)
    if args.limit is not None:
        print('UWAGA: limit danych = test techniczny, nie finalny eksperyment.', flush=True)
    for wymiar in config['latent_dims']:
        for seed in args.seeds:
            for rodzaj in ('AE', 'VAE'):
                run = folder / f'{rodzaj}_d{wymiar}_seed{seed}'
                print(f'\n===== {rodzaj}: d={wymiar}, seed={seed} =====', flush=True)
                model, _ = trenuj(dane['train'], dane['validation'], run, rodzaj,
                                   wymiar, seed, args.epochs, args.batch_size,
                                   edge_weight, args.beta, u.CIERPLIWOSC)
                del model
    tf.keras.backend.clear_session()
    analizuj(dane, folder)


if __name__ == '__main__':
    main()
