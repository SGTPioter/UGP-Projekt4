"""Run: sprawdz, czy AE potrafi zapamietac 16 map. To NIE jest wynik testowy."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

# Run dziala takze bez ustawiania katalogu roboczego w PyCharmie.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datetime import datetime
import argparse
import numpy as np
import ustawienia as u
from ae_vae.dane import wczytaj_dane, zapisz_json
from ae_vae.trening import trenuj, metryki_obrazow
from ae_vae.ocena import siatka, zapisz_figure
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=u.EPOKI_DIAGNOSTYKI)
    parser.add_argument('--output', default=str(u.KATALOG_WYNIKOW))
    args = parser.parse_args()
    dane, opis = wczytaj_dane(u.SCIEZKA_DANYCH, 128, u.ZIARNO_PODZIALU,
                              u.UDZIAL_WALIDACJI, wczytaj_test=False,
                              sposob_podzialu=u.SPOSOB_PODZIALU, test=u.UDZIAL_TESTU)
    # Probki z calego zakresu wyrazistosci krawedzi, zamiast samych pustych map wody.
    x = dane['train']
    sila = np.abs(np.diff(x, axis=1)).mean(axis=(1, 2, 3))
    idx = np.argsort(sila)[np.linspace(0, len(x)-1, u.LICZBA_MAP_DIAGNOSTYKI, dtype=int)]
    x = x[idx]
    folder = Path(args.output)/datetime.now().strftime('diagnostyka_%Y%m%d_%H%M%S_%f')
    model, info = trenuj(x, None, folder, 'AE', 16, 42, args.epochs, 8,
                         u.WAGA_KRAWEDZI, patience=0)
    pred = model.predict(x, batch_size=8, verbose=0)
    metryki = metryki_obrazow(x, pred, 8)
    baseline = np.broadcast_to(x.mean(axis=0), x.shape)
    bazowe = metryki_obrazow(x, baseline, 8)
    wynik = {k: float(v.mean()) for k, v in metryki.items()}
    wynik.update({'stage': 'diagnostic_train_only', 'baseline_mse': float(bazowe['mse'].mean()),
                  'baseline_edge_mse': float(bazowe['edge_mse'].mean()),
                  'mse_ratio_to_baseline': float(metryki['mse'].mean()/max(bazowe['mse'].mean(), 1e-12)),
                  'train_files': [opis['files']['train'][i] for i in idx],
                  'note': 'Oceniono te same 16 map, ktore uczestniczyly w treningu. Bez testu.'})
    zapisz_json(folder/'diagnostyka.json', wynik)
    for start in range(0, len(x), 8):
        siatka([x[start:start+8], pred[start:start+8]], ['Oryginal', 'AE'],
               folder/f'rekonstrukcje_{start+1}.png', 'Diagnostyka: zapamietywanie danych treningowych')
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(info['history']['reconstruction_mse'], label='MSE')
    ax.plot(info['history']['edge_mse'], label='Blad krawedzi')
    ax.set(xlabel='Epoka (od 0)', ylabel='Blad', yscale='log')
    ax.legend()
    zapisz_figure(fig, folder/'uczenie.png')
    print(f'\nDiagnostyka zakonczona: {folder}\n{wynik}')
    print('Obejrzyj rekonstrukcje. Kolejny etap: Run na 05_dobierz_konfiguracje.py.')


if __name__ == '__main__':
    main()
