"""Schemat AE/VAE i zestawienia rekonstrukcji. Zadna funkcja nie trenuje modeli."""
import shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import tensorflow as tf

from ae_vae.dane import zapisz_json
from ae_vae.ocena import zapisz_figure
from ae_vae.reprezentacja import cechy_map
from ae_vae.styl import ustaw_ciemny_styl

ustaw_ciemny_styl()


def schemat(katalog, rozmiar, dims):
    katalog = Path(katalog)
    katalog.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.set(xlim=(0, 16), ylim=(0, 9.2))
    ax.axis('off')
    positions = [0.35, 3.45, 6.55, 9.65, 12.75]
    width, height = 2.8, 1.15

    def box(x, y, text, color='#151515', border='#ffffff'):
        patch = FancyBboxPatch((x, y), width, height,
                              boxstyle='round,pad=0.05,rounding_size=0.1',
                              facecolor=color, edgecolor=border, linewidth=1.5)
        ax.add_patch(patch)
        ax.text(x+width/2, y+height/2, text, ha='center', va='center', fontsize=11)

    def arrow(a, b, y):
        ax.add_patch(FancyArrowPatch((a+width+0.07, y+height/2),
                                    (b-0.09, y+height/2),
                                    arrowstyle='-|>', mutation_scale=17, color='#ffffff', linewidth=1.5))

    fig.suptitle('AE i VAE: rekonstrukcja oraz generowanie', fontsize=20, fontweight='bold', color='#ffffff')
    ax.text(0.3, 8.5, 'AE — rekonstrukcja konkretnej mapy', fontsize=14, fontweight='bold')
    row1 = [f'Mapa wejściowa\n{rozmiar} × {rozmiar} RGB', 'Enkoder',
            'Kod z\nd liczb', 'Dekoder', 'Rekonstrukcja\ntej samej mapy']
    for i, text in enumerate(row1):
        box(positions[i], 6.9, text, '#302515' if i == 2 else '#151515')
    for a,b in zip(positions[:-1], positions[1:]): arrow(a,b,6.9)
    ax.text(7.95, 6.6, f'Przestrzeń ukryta: d ∈ {{{", ".join(map(str,dims))}}}',
            ha='center', fontsize=11, color='#ffffff')
    ax.text(0.3, 5.85, 'VAE — rekonstrukcja; enkoder opisuje rozkład kodu', fontsize=14, fontweight='bold')
    row2 = [f'Mapa wejściowa\n{rozmiar} × {rozmiar} RGB', 'Enkoder\nμ i log(σ²)',
            'Trening: z = μ + σ ⊙ ε\nOcena: z = μ', 'Dekoder', 'Rekonstrukcja\ntej samej mapy']
    for i, text in enumerate(row2):
        box(positions[i], 4.25, text, '#302515' if i == 2 else '#151515')
    for a,b in zip(positions[:-1], positions[1:]): arrow(a,b,4.25)
    ax.text(7.95, 3.9, 'ε ~ N(0, I); trening uwzględnia rekonstrukcję i regularizację KL',
            ha='center', fontsize=11)
    ax.text(0.3, 3.05, 'VAE — generowanie po treningu, bez mapy wejściowej', fontsize=14, fontweight='bold')
    for i, text in [(2, 'Nowy kod\nz ~ N(0, I)'), (3, 'Ten sam dekoder\nz zapisanymi wagami'),
                    (4, 'Nowy obraz\nbez wzorcowego oryginału')]:
        box(positions[i], 1.45, text, '#302515' if i == 2 else '#151515')
    arrow(positions[2], positions[3], 1.45)
    arrow(positions[3], positions[4], 1.45)
    ax.text(0.4, 1.95, 'Losujemy d współrzędnych.\nNie uruchamiamy enkodera.\nNie zmieniamy wag modeli.', fontsize=11, va='center')
    ax.text(8, 0.65, 'Wąskie gardło wymusza krótki opis obrazu. Generowanie nie gwarantuje poprawnej sieci ulic.',
            ha='center', fontsize=11, color='#ffffff')
    fig.tight_layout(rect=(0,0,1,0.96))
    for ext in ('png', 'svg'):
        fig.savefig(katalog/f'schemat_ae_vae.{ext}', dpi=180, bbox_inches='tight',
                    facecolor='#000000', transparent=False)
    plt.close(fig)


def wybierz_mapy(x, liczba=4, indeksy=None):
    if indeksy is not None:
        wynik = list(indeksy)
        if not wynik or len(wynik) != len(set(wynik)) or any(i<0 or i>=len(x) for i in wynik):
            raise ValueError('Indeksy map musza byc rozne i nalezec do zbioru testowego.')
        return wynik, ['Wskazany indeks']*len(wynik)
    if liczba < 1:
        raise ValueError('Liczba map musi byc dodatnia.')
    # Wybor zalezy tylko od wygladu oryginalow, nigdy od bledu modeli.
    cechy = cechy_map(x)
    r,g,b = x[...,0],x[...,1],x[...,2]
    orange = ((r>g+0.05) & (g>b+0.05)).mean(axis=(1,2))
    propozycje = [(0,'Stały indeks 0'), (int(np.argmax(cechy[:,1])),'Najwięcej niebieskich pikseli'),
                  (int(np.argmax(cechy[:,2])),'Najwięcej zielonych pikseli'),
                  (int(np.argmax(orange)),'Najwięcej pomarańczowych pikseli'),
                  (int(np.argmax(cechy[:,3])),'Największe lokalne zmiany pikseli')]
    propozycje += [(int(i),'Równomierne indeksy') for i in np.linspace(0,len(x)-1,len(x),dtype=int)]
    wynik, opis = [], []
    for i, powod in propozycje:
        if i not in wynik:
            wynik.append(i); opis.append(powod)
        if len(wynik) == min(liczba,len(x)):
            break
    return wynik, opis


def porownanie_wymiarow(folder, config, dane, katalog, seed=42, liczba=4, indeksy=None):
    folder, katalog = Path(folder), Path(katalog)
    katalog.mkdir(parents=True, exist_ok=True)
    tablice = katalog/'dane_porownania'
    tablice.mkdir(exist_ok=True)
    if seed not in config['seeds']:
        raise ValueError(f'Brak wytrenowanych modeli dla seed={seed}. Dostepne: {config["seeds"]}')
    idx, powody = wybierz_mapy(dane['test'], liczba, indeksy)
    x = dane['test'][idx]
    manifest = {'experiment': str(folder), 'seed': seed,
                'selection': 'Wybór ilustracyjny na podstawie oryginałów, bez błędów modeli; nie jest próbą losową.',
                'maps': [{'test_index': i, 'test_file':config['data']['files']['test'][i], 'reason':p}
                         for i,p in zip(idx,powody)], 'latent_dims':config['latent_dims'],
                'vae_reconstruction':'Dekodowanie średniej μ, bez losowania.',
                'training_performed':False}
    for rodzaj in ('AE','VAE'):
        cols = 1+len(config['latent_dims'])
        fig, osie = plt.subplots(len(x), cols, figsize=(2.8*cols,2.7*len(x)), squeeze=False)
        for row, obraz in enumerate(x):
            osie[row,0].imshow(obraz, vmin=0, vmax=1, interpolation='nearest')
            osie[row,0].set_ylabel(f'Test #{idx[row]}', fontsize=11)
        osie[0,0].set_title('Oryginał', fontsize=13)
        for col,d in enumerate(config['latent_dims'],1):
            run = folder/f'{rodzaj}_d{d}_seed{seed}'
            enc = tf.keras.models.load_model(run/'encoder.keras', compile=False)
            dec = tf.keras.models.load_model(run/'decoder.keras', compile=False)
            z = enc.predict(x, batch_size=config['batch_size'], verbose=0)
            z = z[0] if rodzaj == 'VAE' else z
            pred = dec.predict(z, batch_size=config['batch_size'], verbose=0)
            np.savez_compressed(tablice/f'{rodzaj}_d{d}_seed{seed}_wybrane.npz',
                                test_indices=np.asarray(idx), original=x, reconstruction=pred)
            for row, obraz in enumerate(pred):
                osie[row,col].imshow(np.clip(obraz,0,1), interpolation='nearest')
            osie[0,col].set_title(f'd = {d}', fontsize=13)
            del enc, dec
            tf.keras.backend.clear_session()
        for ax in osie.flat:
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f'{rodzaj}: te same mapy, różne wymiary przestrzeni ukrytej\n'
                     f'seed = {seed}' + ('; rekonstrukcja z μ' if rodzaj=='VAE' else ''), fontsize=16)
        zapisz_figure(fig, katalog/f'rekonstrukcje_wymiary_{rodzaj}_seed{seed}.png')
    zapisz_json(katalog/'opis_ilustracji.json', manifest)
    return manifest


def zbierz_gotowe_obrazy(folder, config, katalog, seed):
    """Zbierz istniejace ilustracje do jednego folderu raportowego."""
    folder, katalog = Path(folder), Path(katalog)
    skopiowane = []
    sources = [('porownanie_metryk.png','porownanie_metryk.png')]
    sources += [('cechy_reprezentacji.png', 'cechy_reprezentacji.png')]
    sources += [(f'd{d}_seed{seed}_{typ}.png', f'd{d}_seed{seed}_{typ}.png')
                for d in config['latent_dims']
                for typ in ('latent', 'generowanie', 'interpolacja', 'rekonstrukcje')]
    d = 16 if 16 in config['latent_dims'] else config['latent_dims'][-1]
    sources += [(f'{m}_d{d}_seed{seed}/sasiedzi_latent.png',f'sasiedzi_{m}_d{d}_seed{seed}.png')
                for m in ('AE','VAE')]
    for src,dst in sources:
        if (folder/src).is_file():
            shutil.copy2(folder/src,katalog/dst)
            skopiowane.append({'source':str(folder/src),'copy':dst})
    return skopiowane
