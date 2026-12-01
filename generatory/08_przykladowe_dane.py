"""Run: poziomy pasek szesciu oryginalnych map, bez uruchamiania modeli.

Zapisuje PNG z mapami w rozdzielczosci zrodlowej i drugi pasek po przygotowaniu
do modelu (64 x 64 w obecnym eksperymencie). Oba pokazuja te same przyklady.
"""
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import ustawienia as u
from ae_vae.eksperyment import wybierz_eksperyment
from ae_vae.styl import ustaw_ciemny_styl


def main():
    ustaw_ciemny_styl()
    folder, config = wybierz_eksperyment(u.EKSPERYMENT_DO_ANALIZY)
    out = u.KATALOG_ILUSTRACJI/folder.name
    out.mkdir(parents=True, exist_ok=True)
    # Wybor ilustracyjny; te same przyklady przy kazdym uruchomieniu.
    indeksy = [0, 274, 374, 403, 548, 822]
    pliki = config['data']['files']['test']
    indeksy = [i for i in indeksy if i < len(pliki)]
    wybrane = [pliki[i] for i in indeksy]
    source = Path(config['data']['source'])
    if not source.exists():
        source = u.SCIEZKA_DANYCH
    obrazy = {}
    if source.is_dir():
        obrazy = {n: (source/n).read_bytes() for n in wybrane}
    elif zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            obrazy = {n: archive.read(n) for n in wybrane}
    else:
        with tarfile.open(source, 'r|*') as archive:
            for member in archive:
                if member.name in wybrane:
                    with archive.extractfile(member) as f:
                        obrazy[member.name] = f.read()
                if len(obrazy) == len(wybrane):
                    break
    mapy = []
    for name in wybrane:
        with Image.open(io.BytesIO(obrazy[name])) as image:
            image = ImageOps.exif_transpose(image).convert('RGB')
            w, h = image.size
            assert w == 2*h, f'Nieoczekiwany format pary: {name}'
            mapy.append(image.crop((w//2, 0, w, h)))
    size = config['data']['image_size']
    for suffix, samples in [
        ('oryginalne', mapy),
        (f'{size}px', [m.resize((size,size), Image.Resampling.LANCZOS) for m in mapy]),
    ]:
        fig, axes = plt.subplots(1,len(samples),figsize=(18,3),squeeze=False)
        for ax, image, index in zip(axes.flat, samples, indeksy):
            ax.imshow(image, interpolation='nearest')
            ax.set_axis_off()
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=.025)
        path = out/f'przykladowe_mapy_pasek_{suffix}.png'
        fig.savefig(path, dpi=220, facecolor='black', transparent=False)
        plt.close(fig)
        print(path)
    (out/'przykladowe_mapy_pasek_opis.json').write_text(json.dumps({
        'source': str(source),
        'selection': 'Szesc wskazanych indeksow testowych; wybor ilustracyjny, nie proba losowa.',
        'maps': [{'test_index': i, 'file': n} for i,n in zip(indeksy,wybrane)],
        'crop': 'Prawa polowa pary: mapa. Bez zmian kolorow.',
        'model_image_size': size,
    }, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
