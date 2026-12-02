"""Run: porownanie 64/128 i MSE/MSE+krawedzie. Wylacznie trening i walidacja."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

# Run dziala takze bez ustawiania katalogu roboczego w PyCharmie.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from datetime import datetime
import numpy as np
import tensorflow as tf
import ustawienia as u
from ae_vae.dane import wczytaj_dane, zapisz_json
from ae_vae.trening import trenuj, metryki_obrazow
from ae_vae.ocena import siatka, zapisz_csv


def uzupelnij_roznice_ssim(wyniki):
    """Roznice w jednostkach SSIM, bez zamiany na procenty jakosci obrazu."""
    baseline = next(float(r['validation_ssim_128']) for r in wyniki
                    if int(r['image_size']) == 64 and float(r['edge_weight']) == 0)
    return [{**r, 'delta_ssim_vs_64_mse': float(r['validation_ssim_128']) - baseline}
            for r in wyniki]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=u.EPOKI_DOBORU)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--output', default=str(u.KATALOG_WYNIKOW))
    args = parser.parse_args()
    root = Path(args.output)
    folder = root/datetime.now().strftime('dobor_%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    dane128, opis128 = wczytaj_dane(u.SCIEZKA_DANYCH, 128, u.ZIARNO_PODZIALU,
                                    u.UDZIAL_WALIDACJI, args.limit, wczytaj_test=False,
                                    sposob_podzialu=u.SPOSOB_PODZIALU, test=u.UDZIAL_TESTU)
    print(f"Podzial 70/15/15: {opis128['counts']}; test nie jest odczytywany.", flush=True)
    cel = dane128['validation']
    idx = np.linspace(0, len(cel)-1, min(8, len(cel)), dtype=int)
    wyniki, wiersze, etykiety, opisy = [], [cel[idx]], ['Oryginal 128'], {}
    for rozmiar in (64, 128):
        dane, opis = (dane128, opis128) if rozmiar == 128 else wczytaj_dane(
            u.SCIEZKA_DANYCH, 64, u.ZIARNO_PODZIALU, u.UDZIAL_WALIDACJI,
            args.limit, wczytaj_test=False,
            sposob_podzialu=u.SPOSOB_PODZIALU, test=u.UDZIAL_TESTU)
        opisy[rozmiar] = opis
        for waga in (0.0, u.WAGA_KRAWEDZI):
            nazwa = f'AE_d16_size{rozmiar}_edge{waga:g}'
            print(f'\nDobor konfiguracji: {nazwa}', flush=True)
            model, info = trenuj(dane['train'], dane['validation'], folder/nazwa,
                                 'AE', 16, 42, args.epochs, u.BATCH_SIZE, waga,
                                 patience=u.CIERPLIWOSC)
            pred = model.predict(dane['validation'], batch_size=u.BATCH_SIZE, verbose=0)
            # Wszystkie warianty oceniamy na tej samej siatce 128 i tych samych obrazach.
            if rozmiar != 128:
                pred = tf.image.resize(pred, (128, 128), method='bilinear').numpy()
            m = metryki_obrazow(cel, pred, u.BATCH_SIZE)
            wyniki.append({'name': nazwa, 'image_size': rozmiar, 'edge_weight': waga,
                           **{f'validation_{k}_128': float(v.mean()) for k, v in m.items()},
                           'epochs_run': info['epochs_run'], 'best_epoch': info['best_epoch']})
            wiersze.append(pred[idx])
            etykiety.append(f'{rozmiar}, edge={waga:g}')
            del model
    wyniki = uzupelnij_roznice_ssim(wyniki)
    zapisz_csv(folder/'porownanie_walidacyjne.csv', wyniki)
    siatka(wiersze, etykiety, folder/'rekonstrukcje_walidacyjne.png',
           'Dobor konfiguracji AE d=16: wspolna ocena na 128x128')
    best = max(wyniki, key=lambda r: (r['validation_ssim_128'], -r['validation_edge_mse_128']))
    wybor = {**best, 'source': str(u.SCIEZKA_DANYCH), 'data': opisy[best['image_size']],
             'architecture': 'conv_v2', 'loss_scale': u.SKALA_STRATY,
             'learning_rate': u.LEARNING_RATE, 'batch_size': u.BATCH_SIZE,
             'selection_folder': str(folder), 'smoke_test': args.limit is not None,
             'criterion': 'Maksymalne SSIM walidacji na wspolnej siatce 128; remis: minimalne edge MSE.',
             'scope': 'Wstepny dobor na AE d=16, seed=42; bez obrazow testowych.'}
    zapisz_json(folder/'wybrana_konfiguracja.json', wybor)
    # Proba techniczna nie moze zastapic konfiguracji do finalnego badania.
    if args.limit is None:
        zapisz_json(root/'wybrana_konfiguracja.json', wybor)
    print(f'\nWybrano {best["name"]}. Wyniki: {folder}')
    print('Obejrzyj rekonstrukcje_walidacyjne.png. Nastepnie Run na 02_trenuj.py.')


if __name__ == '__main__':
    main()
