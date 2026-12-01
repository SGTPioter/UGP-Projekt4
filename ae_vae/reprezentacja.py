"""Sasiedztwo kodow i prosta ocena informacji o cechach obrazu."""
import numpy as np
from sklearn.neighbors import NearestNeighbors


def cechy_map(x):
    """Obserwowalne cechy RGB. Progi kolorow nie sa segmentacja semantyczna."""
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    return np.column_stack([
        x.mean(axis=(1, 2, 3)),
        ((b > r + 0.06) & (b > g + 0.015)).mean(axis=(1, 2)),
        ((g > r + 0.025) & (g > b + 0.025)).mean(axis=(1, 2)),
        (np.abs(np.diff(x, axis=1)).mean(axis=(1, 2, 3)) +
         np.abs(np.diff(x, axis=2)).mean(axis=(1, 2, 3))) / 2,
    ])


NAZWY_CECH = ['srednia_jasnosc_RGB', 'udzial_niebieskich_pikseli',
              'udzial_zielonych_pikseli', 'srednia_roznica_sasiednich_pikseli']


def raport_sasiadow(dane, opis, z_train, z_test, folder, model, wymiar, seed):
    from ae_vae.ocena import zapisz_csv, zapisz_figure
    import matplotlib.pyplot as plt
    k = min(5, len(z_train))
    # Surowa odleglosc euklidesowa w pelnym kodzie; PCA tylko do rysowania.
    nn = NearestNeighbors(n_neighbors=k, metric='euclidean').fit(z_train)
    dist, ind = nn.kneighbors(z_test)
    idx = np.linspace(0, len(z_test)-1, min(5, len(z_test)), dtype=int)
    fig, osie = plt.subplots(len(idx), k+1, figsize=(2*(k+1), 2.2*len(idx)), squeeze=False)
    rows = []
    for r, query in enumerate(idx):
        osie[r, 0].imshow(dane['test'][query])
        osie[r, 0].set_title(f'Test #{query}')
        for j, neighbor in enumerate(ind[query]):
            osie[r, j+1].imshow(dane['train'][neighbor])
            osie[r, j+1].set_title(f'Sasiad {j+1}, d={dist[query,j]:.2f}')
        for ax in osie[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f'{model}, d={wymiar}: mapa testowa i 5 najblizszych map treningowych')
    zapisz_figure(fig, folder/'sasiedzi_latent.png')
    for query in range(len(z_test)):
        for j, neighbor in enumerate(ind[query]):
            rows.append({'test_index': query, 'test_file': opis['files']['test'][query],
                         'neighbor_rank': j+1, 'train_index': int(neighbor),
                         'train_file': opis['files']['train'][neighbor],
                         'latent_euclidean_distance': float(dist[query, j])})
    zapisz_csv(folder/'sasiedzi_latent.csv', rows)
    features_train = cechy_map(dane['train'])
    features_test = cechy_map(dane['test'])
    predicted = features_train[ind].mean(axis=1)
    baseline = features_train.mean(axis=0)
    mae = np.abs(predicted-features_test).mean(axis=0)
    mae_base = np.abs(baseline-features_test).mean(axis=0)
    feature_rows = []
    for j, name in enumerate(NAZWY_CECH):
        feature_rows.append({'model': model, 'latent_dim': wymiar, 'seed': seed,
                             'feature': name, 'knn_k': k, 'knn_mae': float(mae[j]),
                             'constant_baseline_mae': float(mae_base[j])})
    # MAE nie laczymy miedzy cechami: maja rozne zakresy i znaczenie.
    zapisz_csv(folder/'cechy_reprezentacji.csv', feature_rows)
    zapisz_csv(folder/'cechy_map_testowych.csv', [
        {'test_index': i, 'test_file': opis['files']['test'][i],
         **{name: float(features_test[i,j]) for j,name in enumerate(NAZWY_CECH)}}
        for i in range(len(features_test))])
    return feature_rows
