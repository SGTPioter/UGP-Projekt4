"""Lokalne dane pix2pix Maps: TAR.GZ, ZIP albo rozpakowany katalog.

W oryginalnych parach zdjecie jest po lewej, mapa po prawej.
Nie pobieramy danych i nie wypakowujemy archiwow na dysk.
"""
import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def zapisz_json(sciezka, dane):
    Path(sciezka).write_text(
        json.dumps(dane, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def wczytaj_dane(sciezka, rozmiar=64, ziarno=42, walidacja=0.15,
                 limit=None, strona="right", wczytaj_test=True,
                 sposob_podzialu='pooled_random_v1', test=0.15):
    """Nowe przebiegi: wspolna pula train/val/test i losowy podzial 70/15/15.

    original_folders zachowuje dokladny podzial dawnych eksperymentow.
    Podzial losowy nie gwarantuje niezaleznosci geograficznej wycinkow.

    Limit jest tylko do sprawdzania programu. Nie uzywaj go w finalnym badaniu.
    Mozna podac strona='full' dla juz wydzielonych map.
    """
    sciezka = Path(sciezka).expanduser().resolve()
    if not sciezka.exists():
        raise FileNotFoundError(
            f"Brak danych: {sciezka}\n"
            "Ustaw SCIEZKA_DANYCH w ustawienia.py albo uzyj --data PELNA_SCIEZKA."
        )
    if rozmiar < 16 or rozmiar % 8:
        raise ValueError("Rozmiar obrazu musi byc >= 16 i podzielny przez 8.")
    if not 0 < walidacja < 1:
        raise ValueError("Udzial walidacji musi byc miedzy 0 a 1.")
    if sposob_podzialu not in {'pooled_random_v1', 'original_folders'}:
        raise ValueError(f'Nieznany sposob podzialu: {sposob_podzialu}')
    if sposob_podzialu == 'pooled_random_v1' and not (0 < test < 1 and walidacja+test < 1):
        raise ValueError('Udzialy walidacji i testu musza byc dodatnie i sumowac sie do mniej niz 1.')
    if limit is not None and limit < 8:
        raise ValueError("Limit musi wynosic co najmniej 8.")

    uchwyt = None
    if sciezka.is_dir():
        nazwy = [p.relative_to(sciezka).as_posix()
                 for p in sciezka.rglob('*') if p.is_file()]
        def odczytaj(nazwa):
            return (sciezka / nazwa).read_bytes()
    elif zipfile.is_zipfile(sciezka):
        uchwyt = zipfile.ZipFile(sciezka)
        nazwy = uchwyt.namelist()
        odczytaj = uchwyt.read
    elif tarfile.is_tarfile(sciezka):
        uchwyt = tarfile.open(sciezka)
        czlonkowie = {m.name: m for m in uchwyt.getmembers() if m.isfile()}
        nazwy = list(czlonkowie)
        def odczytaj(nazwa):
            with uchwyt.extractfile(czlonkowie[nazwa]) as plik:
                return plik.read()
    else:
        raise ValueError("Podaj katalog, ZIP lub TAR.GZ zbioru Maps.")

    try:
        grupy = {"train": [], "val": [], "test": []}
        for nazwa in sorted(nazwy):
            p = Path(nazwa.replace('\\', '/'))
            if p.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
                continue
            for grupa in grupy:
                if grupa in p.parts[:-1]:
                    grupy[grupa].append(nazwa)
                    break
        rng = np.random.default_rng(ziarno)
        if sposob_podzialu == 'pooled_random_v1':
            pula = np.asarray(sorted(n for lista in grupy.values() for n in lista))
            if len(pula) < 8:
                raise ValueError('Oczekiwano co najmniej 8 obrazow w folderach train/val/test.')
            pula = pula[rng.permutation(len(pula))]
            if limit is not None:
                pula = pula[:limit]
            n_val = max(1, round(len(pula)*walidacja))
            n_test = max(1, round(len(pula)*test))
            if n_val+n_test >= len(pula):
                raise ValueError('Za malo obrazow po podziale trening/walidacja/test.')
            n_train = len(pula)-n_val-n_test
            podzial = {'train':pula[:n_train].tolist(),
                       'validation':pula[n_train:n_train+n_val].tolist(),
                       'test':pula[n_train+n_val:].tolist()}
            test_grupa = 'pooled_train_val_test'
        else:
            # Zgodnosc wsteczna: zachowaj kolejnosc i skrot starych danych.
            test_grupa = 'test' if grupy['test'] else 'val'
            if len(grupy['train']) < 8 or not grupy[test_grupa]:
                raise ValueError('Oczekiwano obrazow w folderach train oraz val (lub test).')
            trening = np.asarray(grupy['train'])[rng.permutation(len(grupy['train']))]
            test_nazwy = np.asarray(grupy[test_grupa])
            if limit is not None:
                trening = trening[:limit]
                test_nazwy = test_nazwy[np.random.default_rng(ziarno+1).permutation(len(test_nazwy))][:limit]
            n_val = max(1, round(len(trening)*walidacja))
            if n_val >= len(trening):
                raise ValueError('Za malo obrazow po podziale trening/walidacja.')
            podzial = {'train':trening[n_val:].tolist(),
                       'validation':trening[:n_val].tolist(),'test':test_nazwy.tolist()}
        if isinstance(uchwyt, tarfile.TarFile):
            # GZIP: odczytujemy w kolejnosci polozenia w archiwum. Losowe cofanie
            # strumienia dla kazdego obrazu wymagaloby wielokrotnej dekompresji.
            wybrane = {n for grupa, lista in podzial.items() for n in lista
                       if wczytaj_test or grupa != 'test'}
            bufor = {}
            for nazwa in sorted(wybrane, key=lambda n: czlonkowie[n].offset_data):
                with uchwyt.extractfile(czlonkowie[nazwa]) as plik:
                    bufor[nazwa] = plik.read()
            odczytaj = bufor.pop  # Zwolnij bajty JPG po przetworzeniu obrazu.
        obrazy = {}
        skrot = hashlib.sha256()
        for grupa, lista in podzial.items():
            if grupa == 'test' and not wczytaj_test:
                continue  # Dobor konfiguracji nie odczytuje obrazow testowych.
            wynik = []
            for nazwa in lista:
                with Image.open(io.BytesIO(odczytaj(nazwa))) as surowy:
                    obraz = ImageOps.exif_transpose(surowy).convert('RGB')
                    w, h = obraz.size
                    if strona != 'full':
                        if w != 2 * h:
                            raise ValueError(
                                f"{nazwa}: rozmiar {w}x{h}, oczekiwano pary 2:1. "
                                "Dla pojedynczych map ustaw --side full."
                            )
                        obraz = obraz.crop((w // 2, 0, w, h) if strona == 'right'
                                           else (0, 0, w // 2, h))
                    obraz = obraz.resize((rozmiar, rozmiar), Image.Resampling.LANCZOS)
                    tablica = np.asarray(obraz, dtype=np.uint8)
                    skrot.update(grupa.encode())
                    skrot.update(nazwa.replace('\\', '/').encode())
                    skrot.update(tablica.tobytes())
                    wynik.append(tablica)
            obrazy[grupa] = np.stack(wynik).astype('float32') / 255.0
        opis = {"source": str(sciezka), "image_size": rozmiar, "side": strona,
                "split_seed": ziarno, "validation_fraction": walidacja,
                "split_strategy": sposob_podzialu,
                "test_fraction": test if sposob_podzialu == 'pooled_random_v1' else None,
                "training_fraction": 1-walidacja-test if sposob_podzialu == 'pooled_random_v1' else None,
                "source_folder_counts": {k:len(v) for k,v in grupy.items()},
                "limit": limit, "sha256_preprocessed": skrot.hexdigest(),
                "files": podzial, "test_source_folder": test_grupa,
                "counts": {k: len(v) for k, v in podzial.items()},
                "test_loaded": wczytaj_test}
        return obrazy, opis
    finally:
        if uchwyt is not None:
            uchwyt.close()
