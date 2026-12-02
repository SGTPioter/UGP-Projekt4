"""Run: 24 roznorodne oryginalne mapy na poziomej stronie A4, bez podpisow.

Dobor ilustracyjny wedlug wygladu oryginalow, bez modeli i ich wynikow.
Nie jest to losowa ani statystycznie reprezentatywna proba danych.
"""
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import ustawienia as u
from ae_vae.dane import wczytaj_dane
from ae_vae.eksperyment import wybierz_eksperyment
from ae_vae.styl import ustaw_ciemny_styl


def wybierz_roznorodne(x, n=24):
    # Udzial barw, przestrzenny uklad kolorow i lokalne zmiany jasnosci.
    r,g,b = x[...,0],x[...,1],x[...,2]
    masks = np.stack([(b>r+.06)&(b>g+.015),
                      (g>r+.025)&(g>b+.025),
                      (r>g+.05)&(g>b+.05)],axis=-1)
    colors = masks.mean(axis=(1,2))
    spatial = x.reshape(len(x),8,8,8,8,3).mean(axis=(2,4)).reshape(len(x),-1)
    layout = masks.reshape(len(x),4,16,4,16,3).mean(axis=(2,4)).reshape(len(x),-1)
    gray = x.mean(axis=-1)
    dx=np.diff(gray,axis=2);dy=np.diff(gray,axis=1)
    edges=np.column_stack([np.abs(dx).mean(axis=(1,2)),np.abs(dy).mean(axis=(1,2))])
    blocks=[]
    for features,floor in [(spatial,.04),(layout,.08),(colors,.08),(edges,.005)]:
        blocks.append((features-features.mean(axis=0))/np.maximum(features.std(axis=0),floor)/np.sqrt(features.shape[1]))
    features=np.concatenate(blocks,axis=1)
    # Odrzucamy niemal jednolite wycinki, by nie zajmowaly planszy samym kolorem.
    allowed=x.std(axis=(1,2)).mean(axis=1)>.018
    # Rowne miejsce dla map miejskich, duzych drog, zieleni i wody.
    # Progi sa opisem kolorystyki, nie etykietami rodzaju terenu.
    water=colors[:,0]>.18
    green=(colors[:,1]>.40)&~water
    roads=(colors[:,2]>.025)&~water&~green
    urban=~(water|green|roads)
    groups=[urban,roads,green,water]
    selected=[]
    distances=np.full(len(x),np.inf)
    for group in groups:
        candidates=np.flatnonzero(group&allowed)
        for _ in range(min(n//4,len(candidates))):
            available=np.setdiff1d(candidates,selected)
            index=0 if not selected and 0 in available else int(available[np.argmax(distances[available])])
            selected.append(index)
            distances=np.minimum(distances,((features-features[index])**2).sum(axis=1))
    assert len(selected)==n, 'Za malo roznych map w grupach kolorystycznych.'
    return selected


def main():
    ustaw_ciemny_styl()
    folder,config=wybierz_eksperyment(u.EKSPERYMENT_DO_ANALIZY)
    out=u.KATALOG_ILUSTRACJI/folder.name
    out.mkdir(parents=True,exist_ok=True)
    source=Path(config['data']['source'])
    if not source.exists(): source=u.SCIEZKA_DANYCH
    data,description=wczytaj_dane(source,rozmiar=64,
        ziarno=config['data']['split_seed'],walidacja=config['data']['validation_fraction'],
        sposob_podzialu=config['data'].get('split_strategy','original_folders'),
        test=config['data'].get('test_fraction') or .15)
    idx=wybierz_roznorodne(data['test'])
    names=[description['files']['test'][i] for i in idx]
    raw={}
    if source.is_dir():
        raw={n:(source/n).read_bytes() for n in names}
    elif zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            raw={n:archive.read(n) for n in names}
    else:
        with tarfile.open(source,'r|*') as archive:
            for member in archive:
                if member.name in names:
                    with archive.extractfile(member) as f: raw[member.name]=f.read()
                if len(raw)==len(names): break
    fig,axes=plt.subplots(4,6,figsize=(297/25.4,210/25.4),squeeze=False)
    for ax,name in zip(axes.flat,names):
        with Image.open(io.BytesIO(raw[name])) as image:
            image=ImageOps.exif_transpose(image).convert('RGB')
            w,h=image.size
            assert w==2*h
            image=image.crop((w//2,0,w,h))
            ax.imshow(image,interpolation='nearest')
        ax.set_axis_off()
    fig.subplots_adjust(left=.01,right=.99,bottom=.035,top=.965,wspace=.025,hspace=.025)
    path=out/'przykladowe_mapy_plansza_A4.png'
    fig.savefig(path,dpi=300,facecolor='black',transparent=False)
    plt.close(fig)
    (out/'przykladowe_mapy_plansza_opis.json').write_text(json.dumps({
        'source':str(source),
        'selection':'Ilustracyjny dobor po 6 map z czterech grup kolorystycznych (miejskie, duze drogi, zielen, woda); w grupach roznorodnosc ukladu barw i zmian pikseli. Progi RGB nie sa etykietami terenu. Nie jest proba losowa.',
        'maps':[{'test_index':i,'file':name} for i,name in zip(idx,names)],
        'layout':'6 kolumn x 4 wiersze, pozioma strona A4, 300 dpi; bez podpisow',
        'crop':'Prawa polowa pary. Oryginalna kolorystyka i caly wycinek mapy.',
    },ensure_ascii=False,indent=2),encoding='utf-8')
    print(path)


if __name__=='__main__':
    main()
