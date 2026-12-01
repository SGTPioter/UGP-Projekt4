"""Trening AE i VAE od zera, nastepnie pelna analiza.

Bez argumentow: ustawienia z ustawienia.py.
Szybki test instalacji (wyniki nie nadaja sie do sprawozdania):
    python 02_trenuj.py --epochs 1 --dims 2 --limit 16 --batch-size 4
"""
import argparse
from datetime import datetime
import os
from pathlib import Path
import time

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import tensorflow as tf

import ustawienia as u
from dane import wczytaj_dane, zapisz_json
from modele import zbuduj_model
from analiza import analizuj, podglad_danych


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=str(u.SCIEZKA_DANYCH))
    parser.add_argument('--side', choices=['right', 'left', 'full'], default='right')
    parser.add_argument('--epochs', type=int, default=u.EPOKI)
    parser.add_argument('--dims', type=int, nargs='+', default=u.WYMIARY_UKRYTE)
    parser.add_argument('--seeds', type=int, nargs='+', default=u.ZIARNA_TRENINGU)
    parser.add_argument('--batch-size', type=int, default=u.BATCH_SIZE)
    parser.add_argument('--image-size', type=int, default=u.ROZMIAR_OBRAZU)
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
    dane, opis = wczytaj_dane(args.data, args.image_size, u.ZIARNO_PODZIALU,
                              u.UDZIAL_WALIDACJI, args.limit, args.side)
    folder = Path(args.output).resolve() / datetime.now().strftime('eksperyment_%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    config = {
        'data': opis, 'latent_dims': sorted(args.dims), 'seeds': args.seeds,
        'epochs': args.epochs, 'batch_size': args.batch_size,
        'learning_rate': u.LEARNING_RATE, 'beta': args.beta,
        'patience': u.CIERPLIWOSC, 'tensorflow': tf.__version__,
        'numpy': np.__version__, 'smoke_test': args.limit is not None,
    }
    zapisz_json(folder / 'eksperyment.json', config)
    podglad_danych(dane, folder)
    print(f'Wyniki: {folder}', flush=True)
    print(f"Liczby obrazow: {opis['counts']}", flush=True)
    print(f'Urzadzenia GPU: {tf.config.list_physical_devices("GPU")}', flush=True)
    if args.limit is not None:
        print('UWAGA: limit danych = test techniczny, nie finalny eksperyment.', flush=True)
    for wymiar in config['latent_dims']:
        for seed in args.seeds:
            for rodzaj in ('AE', 'VAE'):
                tf.keras.backend.clear_session()
                tf.keras.utils.set_random_seed(seed)
                model = zbuduj_model(rodzaj, args.image_size, wymiar, args.beta)
                model.compile(optimizer=tf.keras.optimizers.Adam(
                    learning_rate=u.LEARNING_RATE, clipnorm=5.0))
                run = folder / f'{rodzaj}_d{wymiar}_seed{seed}'
                run.mkdir()
                # Dla obu modeli ten sam podzial i ta sama deterministyczna kolejnosc danych.
                trening = tf.data.Dataset.from_tensor_slices(dane['train'])
                trening = trening.shuffle(len(dane['train']), seed=seed,
                                            reshuffle_each_iteration=True).batch(args.batch_size)
                walidacja = tf.data.Dataset.from_tensor_slices(dane['validation']).batch(args.batch_size)
                callbacki = [
                    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=u.CIERPLIWOSC,
                                                       restore_best_weights=True),
                    tf.keras.callbacks.ModelCheckpoint(str(run / 'best.weights.h5'),
                                                        monitor='val_loss', save_best_only=True,
                                                        save_weights_only=True),
                    tf.keras.callbacks.CSVLogger(str(run / 'historia.csv')),
                ]
                print(f'\n===== {rodzaj}: d={wymiar}, seed={seed} =====', flush=True)
                start = time.perf_counter()
                history = model.fit(trening, validation_data=walidacja,
                                    epochs=args.epochs, callbacks=callbacki, verbose=2)
                sekundy = time.perf_counter() - start
                if not all(np.all(np.isfinite(v)) for v in history.history.values()):
                    raise RuntimeError(f'Niefinitywne wyniki treningu {run}; sprawdz dane i learning rate.')
                # Wczytujemy najlepszy checkpoint jawnie, rowniez po osiagnieciu limitu epok.
                model.load_weights(run / 'best.weights.h5')
                model.enkoder.save(run / 'encoder.keras')
                model.dekoder.save(run / 'decoder.keras')
                zapisz_json(run / 'trening.json', {
                    'history': {k: [float(v) for v in vals] for k, vals in history.history.items()},
                    'seconds': sekundy, 'epochs_run': len(history.epoch),
                    'best_epoch': int(np.argmin(history.history['val_loss'])) + 1,
                    'parameters': model.count_params(),
                })
                del model, trening, walidacja
    tf.keras.backend.clear_session()
    analizuj(dane, folder)


if __name__ == '__main__':
    main()
