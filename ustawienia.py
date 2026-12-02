"""Ustawienia wspolne. Nie uruchamiaj tego modulu jako glownego programu."""
from pathlib import Path

KATALOG_PROJEKTU = Path(__file__).resolve().parent
# Twoje juz pobrane archiwum. Nie trzeba go kopiowac ani rozpakowywac.
SCIEZKA_DANYCH = Path(r"C:\Users\piotr\Downloads\firefo\maps.tar.gz")
# Alternatywa po przeniesieniu danych do projektu:
# SCIEZKA_DANYCH = KATALOG_PROJEKTU / "data" / "maps.tar.gz"
KATALOG_WYNIKOW = KATALOG_PROJEKTU / "wyniki"

ROZMIAR_OBRAZU = 64
WYMIARY_UKRYTE = [2, 8, 16, 32]
ZIARNA_TRENINGU = [42, 123, 2026]
ZIARNO_PODZIALU = 42
# Wspolna pula wszystkich obrazow; jeden staly podzial dla AE i VAE.
SPOSOB_PODZIALU = 'pooled_random_v1'
UDZIAL_WALIDACJI = 0.15
UDZIAL_TESTU = 0.15  # Pozostale 70% sluzy do treningu.
EPOKI = 200
BATCH_SIZE = 32
LEARNING_RATE = 0.0003
BETA_KL = 1.0  # VAE: suma bledow pikseli + beta * KL (potem srednia po batchu).
CIERPLIWOSC = 15

# Etapy przygotowawcze uruchamiane guzikiem Run.
WAGA_KRAWEDZI = 2.0
SKALA_STRATY = 64 * 64 * 3  # Stala: zmiana rozdzielczosci nie zmienia sily KL.
EPOKI_DIAGNOSTYKI = 300
LICZBA_MAP_DIAGNOSTYKI = 16
EPOKI_DOBORU = 150
PLIK_WYBORU = KATALOG_WYNIKOW / 'wybrana_konfiguracja.json'
# None = skrypt 03 sam wybierze najnowszy kompletny eksperyment.
EKSPERYMENT_DO_ANALIZY = None

# Generator ilustracji dziala z zapisanymi modelami, bez treningu.
KATALOG_ILUSTRACJI = KATALOG_PROJEKTU / 'reports' / 'ilustracje'
ZIARNO_ILUSTRACJI = 42
LICZBA_MAP_ILUSTRACJI = 4
# None = deterministyczny wybor wedlug wygladu oryginalow.
# Mozesz wpisac np. [0, 274, 548, 822], aby wskazac konkretne mapy testowe.
INDEKSY_MAP_ILUSTRACJI = None