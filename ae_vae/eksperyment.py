"""Wybor kompletnego eksperymentu i odczyt jego danych bez treningu."""
import json
from pathlib import Path
import ustawienia as u
from ae_vae.dane import wczytaj_dane


def kompletny(folder, config):
    return bool(config.get('latent_dims') and config.get('seeds')) and all(
        (folder/f'{m}_d{d}_seed{s}'/name).is_file()
        for m in ('AE', 'VAE') for d in config['latent_dims'] for s in config['seeds']
        for name in ('encoder.keras', 'decoder.keras', 'trening.json'))


def wybierz_eksperyment(sciezka=None):
    """Bez sciezki: najnowszy kompletny eksperyment, z pominieciem prob technicznych."""
    if sciezka is not None:
        folder = Path(sciezka).expanduser().resolve()
        config = json.loads((folder/'eksperyment.json').read_text(encoding='utf-8'))
        if not kompletny(folder, config):
            raise ValueError(f'Niekompletny eksperyment: {folder}')
        return folder, config
    for folder in sorted(u.KATALOG_WYNIKOW.glob('eksperyment_*'), reverse=True):
        try:
            config = json.loads((folder/'eksperyment.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if not config.get('smoke_test') and kompletny(folder, config):
            return folder, config
    raise FileNotFoundError('Brak kompletnego eksperymentu. Najpierw wykonaj 02_trenuj.py.')


def dane_eksperymentu(config, nowa_sciezka=None):
    opis = config['data']
    dane, nowy = wczytaj_dane(nowa_sciezka or opis['source'], opis['image_size'],
                              opis['split_seed'], opis['validation_fraction'],
                              opis['limit'], opis['side'],
                              sposob_podzialu=opis.get('split_strategy','original_folders'),
                              test=opis.get('test_fraction') or 0.15)
    if nowy['sha256_preprocessed'] != opis['sha256_preprocessed']:
        raise ValueError('Dane lub podzial roznia sie od zapisanego eksperymentu.')
    return dane
