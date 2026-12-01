"""Wspolny trening: te same zasady dla przygotowania i eksperymentu."""
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
import ustawienia as u
from ae_vae.dane import zapisz_json
from ae_vae.modele import zbuduj_model, blad_krawedzi


def trenuj(x, val, folder, rodzaj, wymiar, seed, epoki, batch, edge_weight,
           beta=1.0, patience=15):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = zbuduj_model(rodzaj, x.shape[1], wymiar, beta, edge_weight, u.SKALA_STRATY)
    model.compile(optimizer=tf.keras.optimizers.Adam(u.LEARNING_RATE, clipnorm=5.0))
    train = tf.data.Dataset.from_tensor_slices(x).shuffle(len(x), seed=seed).batch(batch)
    validation = None if val is None else tf.data.Dataset.from_tensor_slices(val).batch(batch)
    monitor = 'reconstruction_mse' if val is None else 'val_loss'
    callbacks = [tf.keras.callbacks.ModelCheckpoint(
        str(folder/'best.weights.h5'), monitor=monitor, mode='min',
        save_best_only=True, save_weights_only=True),
        tf.keras.callbacks.CSVLogger(str(folder/'historia.csv'))]
    if patience:
        callbacks.append(tf.keras.callbacks.EarlyStopping(
            monitor=monitor, mode='min', patience=patience, restore_best_weights=True))
    start = time.perf_counter()
    history = model.fit(train, validation_data=validation, epochs=epoki, callbacks=callbacks, verbose=2)
    if not all(np.isfinite(v).all() for v in history.history.values()):
        raise RuntimeError(f'Niefinitywne wyniki: {folder}')
    model.load_weights(folder/'best.weights.h5')
    model.enkoder.save(folder/'encoder.keras')
    model.dekoder.save(folder/'decoder.keras')
    info = {'history': {k: list(map(float, v)) for k, v in history.history.items()},
            'seconds': time.perf_counter()-start, 'epochs_run': len(history.epoch),
            'best_epoch': int(np.argmin(history.history[monitor]))+1,
            'parameters': model.count_params(), 'selection_monitor': monitor,
            'edge_weight': edge_weight, 'loss_scale': u.SKALA_STRATY}
    zapisz_json(folder/'trening.json', info)
    return model, info


def metryki_obrazow(x, pred, batch=32):
    mse = np.mean((x-pred)**2, axis=(1, 2, 3))
    mae = np.mean(np.abs(x-pred), axis=(1, 2, 3))
    ssim, edge = [], []
    for i in range(0, len(x), batch):
        a = tf.convert_to_tensor(x[i:i+batch], dtype=tf.float32)
        b = tf.convert_to_tensor(pred[i:i+batch], dtype=tf.float32)
        ssim.extend(tf.image.ssim(a, b, max_val=1.0).numpy())
        edge.extend(blad_krawedzi(a, b).numpy())
    return {'mse': mse, 'mae': mae, 'ssim': np.asarray(ssim), 'edge_mse': np.asarray(edge)}
