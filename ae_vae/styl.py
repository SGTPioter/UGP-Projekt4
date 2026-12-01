"""Wspolny ciemny styl ilustracji; nie zmienia danych ani kolorow map."""
import matplotlib


def ustaw_ciemny_styl():
    matplotlib.rcParams.update({
        'figure.facecolor': '#000000',
        'axes.facecolor': '#000000',
        'savefig.facecolor': '#000000',
        'savefig.edgecolor': '#000000',
        'savefig.transparent': False,
        'text.color': '#ffffff',
        'axes.labelcolor': '#ffffff',
        'axes.titlecolor': '#ffffff',
        'axes.edgecolor': '#ffffff',
        'xtick.color': '#ffffff',
        'ytick.color': '#ffffff',
        'grid.color': '#555555',
        'legend.facecolor': '#151515',
        'legend.edgecolor': '#999999',
        'legend.labelcolor': '#ffffff',
        'legend.framealpha': 1.0,
        'axes.prop_cycle': matplotlib.cycler(color=[
            '#56b4e9', '#ffb454', '#7bd88f', '#d2a8ff', '#ff7b86',
        ]),
    })
