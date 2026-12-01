"""Konwolucyjne AE i VAE o porownywalnych enkoderach i dekoderach."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def zbuduj_model(rodzaj, rozmiar, wymiar, beta=1.0, edge_weight=0.0,
                 loss_scale=12288.0):
    if rodzaj not in {'AE', 'VAE'}:
        raise ValueError("Model musi miec rodzaj AE lub VAE.")
    wejscie = keras.Input((rozmiar, rozmiar, 3), name='mapa')
    x = layers.Rescaling(2.0, offset=-1.0)(wejscie)
    for filtry in (16, 32, 64):
        x = layers.Conv2D(filtry, 3, strides=2, padding='same', activation='relu')(x)
        x = layers.Conv2D(filtry, 3, padding='same', activation='relu')(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.LayerNormalization()(x)
    if rodzaj == 'VAE':
        wyjscie = [layers.Dense(wymiar, name='z_mean')(x),
                   layers.Dense(wymiar, name='z_log_var')(x)]
    else:
        wyjscie = layers.Dense(wymiar, name='z')(x)
    enkoder = keras.Model(wejscie, wyjscie, name=f'enkoder_{rodzaj}')

    z = keras.Input((wymiar,), name='kod')
    bok = rozmiar // 8
    x = layers.Dense(bok * bok * 64, activation='relu')(z)
    x = layers.Reshape((bok, bok, 64))(x)
    x = layers.LayerNormalization()(x)
    for filtry in (64, 32, 16):
        x = layers.Conv2DTranspose(filtry, 3, strides=2, padding='same',
                                   activation='relu')(x)
        x = layers.Conv2D(filtry, 3, padding='same', activation='relu')(x)
    wyjscie = layers.Conv2D(3, 3, padding='same', activation='sigmoid')(x)
    dekoder = keras.Model(z, wyjscie, name=f'dekoder_{rodzaj}')
    model = Autoenkoder(enkoder, dekoder, rodzaj, beta, edge_weight, loss_scale)
    model(tf.zeros((1, rozmiar, rozmiar, 3)))
    return model


def blad_krawedzi(x, y):
    """MSE po Sobelu/4; wynik osobno dla kazdego obrazu RGB."""
    return tf.reduce_mean(tf.square((tf.image.sobel_edges(x) -
                                    tf.image.sobel_edges(y)) / 4.0), axis=(1, 2, 3, 4))


class Autoenkoder(keras.Model):
    def __init__(self, enkoder, dekoder, rodzaj, beta, edge_weight=0.0, loss_scale=12288.0):
        super().__init__(name=rodzaj)
        self.enkoder, self.dekoder = enkoder, dekoder
        self.rodzaj, self.beta = rodzaj, beta
        self.edge_weight, self.loss_scale = edge_weight, loss_scale
        self.wskazniki = {n: keras.metrics.Mean(name=n)
                         for n in ('loss', 'reconstruction_mse', 'kl', 'edge_mse')}

    @property
    def metrics(self):
        return list(self.wskazniki.values())

    def call(self, x, training=False):
        """Deterministyczna rekonstrukcja; w VAE dekodujemy srednia mu."""
        z = self.enkoder(x, training=training)
        return self.dekoder(z[0] if self.rodzaj == 'VAE' else z, training=training)

    def policz_straty(self, x, training):
        kod = self.enkoder(x, training=training)
        if self.rodzaj == 'VAE':
            mu, log_var = kod
            epsilon = tf.random.normal(tf.shape(mu))
            z = mu + tf.exp(0.5 * log_var) * epsilon if training else mu
            kl = -0.5 * tf.reduce_sum(1 + log_var - tf.square(mu) - tf.exp(log_var), axis=1)
        else:
            z, kl = kod, tf.zeros(tf.shape(x)[0])
        odtworzone = self.dekoder(z, training=training)
        kwadraty = tf.square(x - odtworzone)
        mse = tf.reduce_mean(kwadraty, axis=(1, 2, 3))
        edge = blad_krawedzi(x, odtworzone)
        koszt = self.loss_scale * (mse + self.edge_weight * edge)
        return koszt + self.beta * kl, mse, kl, edge

    def aktualizuj_wskazniki(self, straty):
        for nazwa, wartosc in zip(('loss', 'reconstruction_mse', 'kl', 'edge_mse'), straty):
            self.wskazniki[nazwa].update_state(wartosc)
        return {n: m.result() for n, m in self.wskazniki.items()}

    def train_step(self, data):
        x, _, _ = keras.utils.unpack_x_y_sample_weight(data)
        with tf.GradientTape() as tape:
            straty = self.policz_straty(x, training=True)
            strata = tf.reduce_mean(straty[0])
            tf.debugging.check_numerics(strata, 'Niefinitywna strata treningowa')
        gradienty = tape.gradient(strata, self.trainable_weights)
        self.optimizer.apply_gradients(zip(gradienty, self.trainable_weights))
        return self.aktualizuj_wskazniki(straty)

    def test_step(self, data):
        x, _, _ = keras.utils.unpack_x_y_sample_weight(data)
        return self.aktualizuj_wskazniki(self.policz_straty(x, training=False))
