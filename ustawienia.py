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
ZIARNA_TRENINGU = [42]  # Np. [42, 123, 2026], jesli chcesz powtorzyc eksperyment.
ZIARNO_PODZIALU = 42
UDZIAL_WALIDACJI = 0.2
EPOKI = 1000
BATCH_SIZE = 32
LEARNING_RATE = 0.001
BETA_KL = 1.0  # VAE: suma bledow pikseli + beta * KL (potem srednia po batchu).
CIERPLIWOSC = 15
