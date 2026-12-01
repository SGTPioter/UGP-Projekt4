"""Ocena zapisanych modeli bez treningu. Wykresy i metryki sa zapisywane na dysk."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ae_vae.styl import ustaw_ciemny_styl

ustaw_ciemny_styl()
import numpy as np
import tensorflow as tf
from sklearn.decomposition import PCA

from ae_vae.dane import zapisz_json
from ae_vae.trening import metryki_obrazow
from ae_vae.reprezentacja import raport_sasiadow


def zapisz_figure(fig, sciezka):
    fig.tight_layout()
    fig.savefig(sciezka, dpi=150, bbox_inches='tight',
                facecolor='#000000', edgecolor='#000000', transparent=False)
    plt.close(fig)


def siatka(wiersze, podpisy, sciezka, tytul):
    n = min(8, *(len(wiersz) for wiersz in wiersze))
    fig, osie = plt.subplots(len(wiersze), n, figsize=(2 * n, 2.2 * len(wiersze)),
                             squeeze=False)
    for r, obrazy in enumerate(wiersze):
        for c in range(n):
            osie[r, c].imshow(np.clip(obrazy[c], 0, 1))
            osie[r, c].set_xticks([])
            osie[r, c].set_yticks([])
            if c == 0:
                osie[r, c].set_ylabel(podpisy[r])
    fig.suptitle(tytul)
    zapisz_figure(fig, sciezka)


def podglad_danych(dane, katalog):
    katalog = Path(katalog)
    katalog.mkdir(parents=True, exist_ok=True)
    siatka([dane[k][:8] for k in ('train', 'validation', 'test')],
           ['Trening', 'Walidacja', 'Test'], katalog / 'podglad_danych.png',
           'Mapy po przygotowaniu: prawe polowy oryginalnych par')


def zapisz_csv(sciezka, wiersze):
    if not wiersze:
        return
    with Path(sciezka).open('w', newline='', encoding='utf-8-sig') as plik:
        writer = csv.DictWriter(plik, fieldnames=list(wiersze[0]))
        writer.writeheader()
        writer.writerows(wiersze)


def reprezentacje(enkoder, obrazy, rodzaj, batch):
    wynik = enkoder.predict(obrazy, batch_size=batch, verbose=0)
    return wynik[0] if rodzaj == 'VAE' else wynik


def analizuj(dane, katalog):
    katalog = Path(katalog)
    config = json.loads((katalog / 'eksperyment.json').read_text(encoding='utf-8'))
    batch = config['batch_size']
    test = dane['test']
    indeksy = np.linspace(0, len(test) - 1, min(8, len(test)), dtype=int)
    przyklady = test[indeksy]
    # Kolor to jasnosc calego obrazu, nie pomiar gestosci ulic ani etykieta miasta.
    kolor = 1 - test.mean(axis=(1, 2, 3))
    srednia = dane['train'].mean(axis=0)
    baseline = float(np.mean((test - srednia) ** 2))
    zapisz_json(katalog / 'baseline.json', {'mean_training_image_test_mse': baseline})
    metryki, pojedyncze, cechy_wyniki = [], [], []

    for wymiar in config['latent_dims']:
        for seed in config['seeds']:
            rekonstrukcje, generacje, interpolacje = [], [], []
            fig_latent, osie = plt.subplots(1, 2, figsize=(12, 5))
            z_losowe = np.random.default_rng(seed).normal(size=(16, wymiar)).astype('float32')
            for numer, rodzaj in enumerate(('AE', 'VAE')):
                folder = katalog / f'{rodzaj}_d{wymiar}_seed{seed}'
                wymagane = ['encoder.keras', 'decoder.keras', 'trening.json']
                if not all((folder / nazwa).is_file() for nazwa in wymagane):
                    raise FileNotFoundError(f'Niekompletny trening: {folder}. Uruchom 02_trenuj.py.')
                encoder = tf.keras.models.load_model(folder / 'encoder.keras', compile=False)
                decoder = tf.keras.models.load_model(folder / 'decoder.keras', compile=False)
                z_test = reprezentacje(encoder, test, rodzaj, batch)
                z_train = reprezentacje(encoder, dane['train'], rodzaj, batch)
                pred = decoder.predict(z_test, batch_size=batch, verbose=0)
                # Wszystkie metryki liczymy tak samo, porcjami, dla AE i VAE.
                m = metryki_obrazow(test, pred, batch)
                mse, mae, ssim, edge = (m[k] for k in ('mse', 'mae', 'ssim', 'edge_mse'))
                cechy_wyniki.extend(raport_sasiadow(
                    dane, config['data'], z_train, z_test, folder, rodzaj, wymiar, seed))
                info = json.loads((folder / 'trening.json').read_text(encoding='utf-8'))
                metryki.append({
                    'model': rodzaj, 'latent_dim': wymiar, 'seed': seed,
                    'test_mse': float(mse.mean()), 'test_mae': float(mae.mean()),
                    'test_ssim': float(ssim.mean()), 'baseline_mse': baseline,
                    'test_edge_mse': float(edge.mean()),
                    'epochs_run': info['epochs_run'], 'best_epoch': info['best_epoch'],
                    'training_seconds': info['seconds'], 'parameters': info['parameters'],
                })
                for i in range(len(test)):
                    pojedyncze.append({'model': rodzaj, 'latent_dim': wymiar, 'seed': seed,
                                       'test_index': i, 'mse': float(mse[i]),
                                       'mae': float(mae[i]), 'ssim': float(ssim[i]),
                                       'edge_mse': float(edge[i]),
                                       'test_file': config['data']['files']['test'][i]})
                rekonstrukcje.append(pred[indeksy])
                generacje.append(decoder.predict(z_losowe, verbose=0))
                t = np.linspace(0, 1, 8, dtype='float32')[:, None]
                punkty = (1-t) * z_test[indeksy[0]] + t * z_test[indeksy[-1]]
                interpolacje.append(decoder.predict(punkty, verbose=0))
                if wymiar == 2:
                    xy = z_test
                    etykiety = ('z1', 'z2')
                else:
                    pca = PCA(n_components=2).fit(z_train)
                    xy = pca.transform(z_test)
                    etykiety = ('PCA 1', 'PCA 2')
                    zapisz_json(folder / 'pca.json', {
                        'explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
                        'fit_on': 'train',
                    })
                np.savez_compressed(folder / 'reprezentacje_testowe.npz', z=z_test, xy=xy)
                zapisz_csv(folder/'kody_testowe.csv', [
                    {'test_index': i, 'test_file': config['data']['files']['test'][i],
                     **{f'z_{j+1}': float(v) for j, v in enumerate(kod)}}
                    for i, kod in enumerate(z_test)])
                punkty = osie[numer].scatter(xy[:, 0], xy[:, 1], c=kolor, s=8,
                                             alpha=0.6, cmap='viridis')
                fig_latent.colorbar(punkty, ax=osie[numer], label='1 - srednia jasnosc RGB')
                osie[numer].set(title=f'{rodzaj}, d={wymiar}',
                                xlabel=etykiety[0], ylabel=etykiety[1])

                historia = info['history']
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.plot(np.arange(1, len(historia['reconstruction_mse']) + 1),
                        historia['reconstruction_mse'],
                        label='Trening (losowanie z)' if rodzaj == 'VAE' else 'Trening')
                ax.plot(np.arange(1, len(historia['val_reconstruction_mse']) + 1),
                        historia['val_reconstruction_mse'],
                        label='Walidacja (mu)' if rodzaj == 'VAE' else 'Walidacja')
                ax.set(xlabel='Epoka', ylabel='MSE na piksel', title=f'{rodzaj}, d={wymiar}')
                ax.legend()
                zapisz_figure(fig, folder / 'krzywe_uczenia.png')

                if rodzaj == 'VAE':
                    fig, ax = plt.subplots(figsize=(7, 4))
                    ax.plot(np.arange(1, len(historia['kl']) + 1), historia['kl'], label='Trening')
                    ax.plot(np.arange(1, len(historia['val_kl']) + 1), historia['val_kl'], label='Walidacja')
                    ax.set(xlabel='Epoka', ylabel='KL na obraz', title=f'VAE, d={wymiar}: regularizacja')
                    ax.legend()
                    zapisz_figure(fig, folder / 'krzywe_kl.png')

                if wymiar == 2:
                    # AE: zakres rzeczywistych kodow; VAE: zakres przyjetego prioru.
                    zakres = (np.quantile(z_train, [0.05, 0.95], axis=0)
                              if rodzaj == 'AE' else np.array([[-2, -2], [2, 2]]))
                    xs = np.linspace(zakres[0, 0], zakres[1, 0], 8)
                    ys = np.linspace(zakres[1, 1], zakres[0, 1], 8)
                    grid = np.array([[x, y] for y in ys for x in xs], dtype='float32')
                    obrazy = decoder.predict(grid, batch_size=batch, verbose=0)
                    bok = test.shape[1]
                    mozaika = obrazy.reshape(8, 8, bok, bok, 3).transpose(0, 2, 1, 3, 4)
                    mozaika = mozaika.reshape(8*bok, 8*bok, 3)
                    fig, ax = plt.subplots(figsize=(8, 8))
                    ax.imshow(mozaika, extent=(xs[0], xs[-1], ys[-1], ys[0]), aspect='auto')
                    ax.set(title=f'{rodzaj}: dekodowanie siatki 2D', xlabel='z1', ylabel='z2')
                    zapisz_figure(fig, folder / 'siatka_latent_2d.png')
                del encoder, decoder

            prefix = f'd{wymiar}_seed{seed}'
            zapisz_figure(fig_latent, katalog / f'{prefix}_latent.png')
            siatka([przyklady, *rekonstrukcje], ['Oryginal', 'AE', 'VAE'],
                   katalog / f'{prefix}_rekonstrukcje.png', f'Te same mapy testowe, d={wymiar}')
            siatka(generacje, ['AE', 'VAE'], katalog / f'{prefix}_generowanie.png',
                   'Te same losowe kody z N(0,I); AE nie jest dopasowywany do tego prioru')
            # Zapisujemy wszystkie 16 wygenerowanych probek, nie tylko osiem z porownania.
            for rodzaj, obrazy in zip(('AE', 'VAE'), generacje):
                siatka([obrazy[:8], obrazy[8:]], ['1-8', '9-16'],
                       katalog / f'{prefix}_{rodzaj}_probki.png', f'{rodzaj}: losowanie z N(0,I)')
            siatka(interpolacje, ['AE', 'VAE'], katalog / f'{prefix}_interpolacja.png',
                   'Interpolacja kodow: od pierwszej do ostatniej mapy z porownania')

    zapisz_csv(katalog / 'metryki.csv', metryki)
    zapisz_csv(katalog / 'metryki_na_obraz.csv', pojedyncze)
    zapisz_csv(katalog / 'cechy_reprezentacji.csv', cechy_wyniki)
    cechy_podsumowanie = []
    for wymiar in config['latent_dims']:
        for rodzaj in ('AE', 'VAE'):
            for cecha in sorted({r['feature'] for r in cechy_wyniki}):
                rows = [r for r in cechy_wyniki if r['model'] == rodzaj and
                        r['latent_dim'] == wymiar and r['feature'] == cecha]
                wartosci = [r['knn_mae'] for r in rows]
                cechy_podsumowanie.append({'model': rodzaj, 'latent_dim': wymiar,
                    'feature': cecha, 'runs': len(rows), 'knn_mae_mean': float(np.mean(wartosci)),
                    'knn_mae_std': float(np.std(wartosci, ddof=1)) if len(rows)>1 else None,
                    'constant_baseline_mae': rows[0]['constant_baseline_mae']})
    zapisz_csv(katalog / 'cechy_reprezentacji_podsumowanie.csv', cechy_podsumowanie)
    fig, osie = plt.subplots(2, 2, figsize=(13, 9))
    for ax, cecha in zip(osie.flat, sorted({r['feature'] for r in cechy_podsumowanie})):
        for rodzaj in ('AE', 'VAE'):
            rows = [r for r in cechy_podsumowanie if r['model']==rodzaj and r['feature']==cecha]
            ax.errorbar([r['latent_dim'] for r in rows], [r['knn_mae_mean'] for r in rows],
                        yerr=[r['knn_mae_std'] or 0 for r in rows], marker='o', label=rodzaj)
        ax.axhline(rows[0]['constant_baseline_mae'], color='#bbbbbb', linestyle='--', label='Stala srednia treningowa')
        ax.set(title=cecha, xlabel='Wymiar przestrzeni ukrytej', ylabel='MAE cechy (5 sasiadow)',
               xticks=config['latent_dims'])
        ax.legend()
    zapisz_figure(fig, katalog/'cechy_reprezentacji.png')
    podsumowanie = []
    for wymiar in config['latent_dims']:
        for rodzaj in ('AE', 'VAE'):
            wiersze = [r for r in metryki if r['model'] == rodzaj and r['latent_dim'] == wymiar]
            rekord = {'model': rodzaj, 'latent_dim': wymiar, 'runs': len(wiersze)}
            for m in ('test_mse', 'test_mae', 'test_ssim', 'test_edge_mse'):
                wartosci = [r[m] for r in wiersze]
                rekord[m + '_mean'] = float(np.mean(wartosci))
                rekord[m + '_std'] = float(np.std(wartosci, ddof=1)) if len(wartosci) > 1 else None
            podsumowanie.append(rekord)
    zapisz_csv(katalog / 'podsumowanie.csv', podsumowanie)
    fig, osie = plt.subplots(1, 4, figsize=(20, 4))
    for ax, metryka in zip(osie, ('test_mse', 'test_mae', 'test_ssim', 'test_edge_mse')):
        for rodzaj in ('AE', 'VAE'):
            w = [r for r in podsumowanie if r['model'] == rodzaj]
            ax.errorbar([r['latent_dim'] for r in w], [r[metryka+'_mean'] for r in w],
                        yerr=[r[metryka+'_std'] or 0 for r in w], marker='o', capsize=3, label=rodzaj)
        if metryka == 'test_mse':
            ax.axhline(baseline, linestyle='--', color='#bbbbbb', label='Sredni obraz treningowy')
        ax.set(xlabel='Wymiar przestrzeni ukrytej', ylabel=metryka, xticks=config['latent_dims'])
        ax.legend()
    zapisz_figure(fig, katalog / 'porownanie_metryk.png')
    uwagi = {
        'evaluation': 'Rekonstrukcja VAE z mu; AE z deterministycznego kodu. Test niewykorzystywany w fit.',
        'loss': ('Trening: loss_scale*(MSE + edge_weight*MSE(Sobel/4)) + beta*KL; AE ma KL=0.'
                 if config.get('architecture') == 'conv_v2' else
                 'Trening wersji 1: suma kwadratow bledow RGB + beta*KL.'),
        'vae_validation': 'Walidacja VAE dekoduje mu, wiec nie jest estymata pelnego oczekiwanego ELBO.',
        'selection': 'Early stopping wedlug val_loss kazdego modelu; porownujemy wspolne metryki testowe.',
        'pca': 'Osobne PCA dopasowane na treningu; osie AE i VAE nie sa wspolnym ukladem wspolrzednych.',
        'color': '1 minus srednia jasnosc RGB; nie jest to gestosc ulic.',
        'neighbors': '5 najblizszych kodow treningowych dla mapy testowej; pelna przestrzen, surowa odleglosc euklidesowa.',
        'representation_features': 'Predykcja prostych cech RGB przez srednia cech 5 sasiadow. Punkt odniesienia: stala srednia treningowa. Progi kolorow nie sa etykietami terenu.',
        'error_bars': 'Odchylenie standardowe pomiedzy ziarnami, nie przedzial ufnosci. Brak odchylenia przy jednym ziarnie.',
        'generation': 'MSE i SSIM oceniaja rekonstrukcje. Nie dowodza poprawnosci nowych sieci ulic.',
        'limitations': [
            'Brak gwarancji przestrzennej niezaleznosci oficjalnych wycinkow: brak wspolrzednych w JPG.',
            'Mapy sa niskokontrastowe: dobra metryka nie gwarantuje zachowania drobnych ulic.',
            'VAE moze tworzyc rozmyte obrazy lub ignorowac kod; sprawdz generacje, interpolacje i KL.',
            'Prosty AE nie narzuca N(0,I), dlatego jego losowe kody moga byc poza obszarem treningowym.',
            'Wyniki z jednym ziarnem nie pozwalaja ocenic zmiennosci pomiedzy treningami.',
        ],
    }
    zapisz_json(katalog / 'jak_interpretowac.json', uwagi)
    print('\nModel  d   seed       MSE       MAE      SSIM')
    for r in metryki:
        print(f"{r['model']:5} {r['latent_dim']:2} {r['seed']:6} "
              f"{r['test_mse']:9.6f} {r['test_mae']:9.6f} {r['test_ssim']:9.6f}")
    print(f'\nWyniki zapisano w: {katalog}')
