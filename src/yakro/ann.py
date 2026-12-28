"""Perceptrons multicouches (Keras / TensorFlow) et boucle d'entraînement configurable.

Le réseau se termine par une couche Softmax (8 neurones) ; la perte opère sur ces probabilités.
Modèles, couches, optimiseurs et régulariseurs sont ceux de Keras 3 (backend TensorFlow). L'entraînement utilise une
boucle personnalisée (GradientTape) qui mesure à chaque époque la perte, l'exactitude et la Macro-F1 en mode inférence
(Dropout désactivé, Batch Normalization sur ses statistiques glissantes) sur l'entraînement et la validation, hors
pénalité L2, pour que les deux courbes soient comparables.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # masque aussi les messages C++ bénins de tf.data
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")  # résultats numériques identiques d'une exécution à l'autre

import time
from dataclasses import asdict, dataclass, field, replace

import keras
import numpy as np
import tensorflow as tf
from imblearn.over_sampling import SMOTE, RandomOverSampler
from keras import layers

from .metrics import f1_macro

ACTIVATIONS = {
    "relu": lambda: layers.Activation("relu"),
    "leaky_relu": lambda: layers.LeakyReLU(negative_slope=0.01),
    "tanh": lambda: layers.Activation("tanh"),
    "gelu": lambda: layers.Activation("gelu"),
}

ES_MIN_DELTA = 1e-5


def configure_tf(threads: int = 1):
    """Réseaux minuscules : un seul thread CPU est plus rapide et rend les calculs déterministes."""
    try:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(threads)
    except RuntimeError:  # TensorFlow déjà initialisé dans cette session
        print("Avertissement : threads TensorFlow déjà fixés, redémarrer le noyau pour les modifier.")
    tf.config.experimental.enable_op_determinism()


def set_seed(seed: int):
    keras.utils.set_random_seed(seed)  # Python, NumPy et TensorFlow


@dataclass(frozen=True)
class TrainConfig:
    # Architecture
    hidden: tuple = (64, 32)
    activation: str = "relu"
    batchnorm: bool = False
    dropout: float = 0.0
    # Optimisation
    optimizer: str = "adam"
    lr: float = 1e-3
    momentum: float = 0.0
    weight_decay: float = 0.0  # décroissance découplée (AdamW)
    l2: float = 0.0  # pénalité L2 explicite (régulariseur des noyaux)
    batch_size: int = 32
    max_epochs: int = 300
    early_stopping: bool = True
    patience: int = 30
    reduce_lr: bool = False
    # Perte et déséquilibre
    loss: str = "ce"  # ce | label_smoothing | focal
    label_smoothing: float = 0.1
    focal_gamma: float = 2.0
    class_weight: bool = False
    resampling: str | None = None  # None | ros | smote

    def with_(self, **kw) -> "TrainConfig":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["hidden"] = "-".join(map(str, self.hidden))
        return d


def build_mlp(n_in, n_out, hidden=(64, 32), activation="relu", batchnorm=False, dropout=0.0, l2=0.0) -> keras.Model:
    """Dense -> (BatchNorm) -> activation -> (Dropout) pour chaque couche cachée, puis Dense Softmax."""
    reg = keras.regularizers.L2(l2) if l2 > 0 else None
    inputs = keras.Input((n_in,))
    x = inputs
    for h in hidden:
        x = layers.Dense(h, kernel_regularizer=reg)(x)
        if batchnorm:
            x = layers.BatchNormalization(momentum=0.9)(x)
        x = ACTIVATIONS[activation]()(x)
        if dropout > 0:
            x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(n_out, activation="softmax", kernel_regularizer=reg)(x)
    return keras.Model(inputs, outputs)


def n_params(model: keras.Model) -> int:
    """Paramètres entraînables (hors statistiques glissantes de la Batch Normalization)."""
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))


class SparseLoss(keras.losses.Loss):
    """Entropie croisée (avec lissage éventuel) ou perte focale sur des étiquettes entières.

    Perte focale multiclasse (Lin et al., 2017) : -(1 - p_t)^gamma * log(p_t).
    Les poids d'échantillons passent par le mécanisme standard de Keras (moyenne pondérée sur le lot).
    """

    def __init__(self, n_classes, kind="ce", smoothing=0.0, gamma=2.0, name="sparse_loss"):
        super().__init__(name=name)
        self.n_classes, self.kind, self.smoothing, self.gamma = n_classes, kind, smoothing, gamma

    def call(self, y_true, y_pred):
        y = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        p = tf.clip_by_value(y_pred, 1e-7, 1.0)
        if self.kind == "focal":
            pt = tf.gather(p, y, axis=1, batch_dims=1)
            return -tf.pow(1.0 - pt, self.gamma) * tf.math.log(pt)
        target = tf.one_hot(y, self.n_classes)
        if self.smoothing > 0:
            target = target * (1.0 - self.smoothing) + self.smoothing / self.n_classes
        return -tf.reduce_sum(target * tf.math.log(p), axis=-1)


def balanced_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    """Poids n / (K * n_k), comme class_weight='balanced' de scikit-learn (moyenne 1 sur les observations)."""
    counts = np.bincount(y, minlength=n_classes)
    return len(y) / (n_classes * np.maximum(counts, 1))


def build_loss(cfg: TrainConfig, n_classes: int) -> SparseLoss:
    if cfg.loss == "focal":
        return SparseLoss(n_classes, "focal", gamma=cfg.focal_gamma)
    return SparseLoss(n_classes, "ce", smoothing=cfg.label_smoothing if cfg.loss == "label_smoothing" else 0.0)


def build_optimizer(cfg: TrainConfig) -> keras.optimizers.Optimizer:
    if cfg.optimizer == "sgd":
        return keras.optimizers.SGD(learning_rate=cfg.lr, momentum=cfg.momentum)
    if cfg.optimizer == "adam":
        return keras.optimizers.Adam(learning_rate=cfg.lr)
    if cfg.optimizer == "rmsprop":
        return keras.optimizers.RMSprop(learning_rate=cfg.lr)
    if cfg.optimizer == "adamw":
        return keras.optimizers.AdamW(learning_rate=cfg.lr, weight_decay=cfg.weight_decay)
    raise ValueError(cfg.optimizer)


def resample(X, y, method, seed):
    """Rééquilibrage appliqué au seul ensemble d'entraînement."""
    if method is None:
        return X, y
    if method == "ros":
        return RandomOverSampler(random_state=seed).fit_resample(X, y)
    if method == "smote":
        k = max(1, min(5, np.bincount(y).min() - 1))
        return SMOTE(k_neighbors=k, random_state=seed).fit_resample(X, y)
    raise ValueError(method)


@dataclass
class TrainResult:
    model: keras.Model
    history: dict = field(default_factory=dict)
    best_epoch: int = 0
    epochs_run: int = 0
    train_time: float = 0.0
    n_params: int = 0


def predict_proba(model: keras.Model, X: np.ndarray) -> np.ndarray:
    return keras.ops.convert_to_numpy(model(np.asarray(X, dtype=np.float32), training=False))


def predict(model, X):
    return predict_proba(model, X).argmax(1)


def best_epoch_of(val_losses, min_delta=ES_MIN_DELTA) -> int:
    """Époque (à partir de 1) de la dernière amélioration d'au moins min_delta de la perte de validation."""
    best, epoch = np.inf, 0
    for i, v in enumerate(val_losses, 1):
        if v < best - min_delta:
            best, epoch = v, i
    return epoch


def f1_macro_fast(y, pred, n_classes) -> float:
    """Macro-F1 identique à sklearn (classes présentes dans y ou pred, zero_division = 0), sans la surcharge de validation."""
    tp = np.bincount(y[y == pred], minlength=n_classes)
    denom = np.bincount(y, minlength=n_classes) + np.bincount(pred, minlength=n_classes)
    present = denom > 0
    return float((2 * tp[present] / denom[present]).mean())


def _make_epoch_fn(model, opt, loss, X, y, w, batch_size, seed):
    """Une époque complète (mélange, lots, rétropropagation, mise à jour) compilée en une seule fonction TensorFlow.

    Boucle d'entraînement personnalisée (GradientTape) : sur ces réseaux minuscules, la chaîne tf.data de model.fit
    coûte plus cher que le calcul. Le mélange est un tirage sans état (graine, époque) : reproductible.
    """
    n = len(X)
    steps = int(np.ceil(n / batch_size))
    Xt, yt = tf.constant(X), tf.constant(y)
    wt = tf.constant(w[y] if w is not None else np.ones(n, np.float32))
    variables = model.trainable_variables
    seed_t = tf.constant(seed, tf.int32)

    @tf.function
    def run_epoch(epoch):
        perm = tf.argsort(tf.random.stateless_uniform([n], seed=tf.stack([seed_t, epoch])))
        for i in tf.range(steps):
            idx = perm[i * batch_size:(i + 1) * batch_size]
            xb, yb, wb = tf.gather(Xt, idx), tf.gather(yt, idx), tf.gather(wt, idx)
            with tf.GradientTape() as tape:
                p = model(xb, training=True)
                total = tf.reduce_mean(loss.call(yb, p) * wb)  # moyenne pondérée sur le lot
                if model.losses:  # pénalité L2 des noyaux
                    total += tf.add_n(model.losses)
            opt.apply_gradients(zip(tape.gradient(total, variables), variables))

    return run_epoch


def _make_eval_fn(model, loss):
    """Perte (hors pénalité L2) et classes prédites en mode inférence."""
    @tf.function
    def evaluate(X, y, w):
        p = model(X, training=False)
        return tf.reduce_mean(loss.call(y, p) * w), tf.argmax(p, axis=1)
    return evaluate


def train_model(cfg: TrainConfig, X_tr, y_tr, X_val, y_val, n_classes: int, seed: int = 0) -> TrainResult:
    """Entraîne un MLP Keras ; avec early_stopping, les poids de l'époque de plus faible perte de validation sont restaurés.

    Réduction du taux d'apprentissage : mêmes règles que keras.callbacks.ReduceLROnPlateau (facteur 0,5, patience 10,
    min_delta 1e-4, plancher 1e-5) appliquées à la perte de validation.
    """
    set_seed(seed)
    w = balanced_weights(y_tr, n_classes).astype(np.float32) if cfg.class_weight else None
    X_fit, y_fit = resample(X_tr, y_tr, cfg.resampling, seed)
    X_fit, y_fit = np.asarray(X_fit, dtype=np.float32), np.asarray(y_fit, dtype=np.int32)
    X_tr, X_val = np.asarray(X_tr, dtype=np.float32), np.asarray(X_val, dtype=np.float32)
    y_tr, y_val = np.asarray(y_tr, dtype=np.int32), np.asarray(y_val, dtype=np.int32)
    ones = lambda y: np.ones(len(y), np.float32)
    w_tr, w_val = (w[y_tr], w[y_val]) if w is not None else (ones(y_tr), ones(y_val))

    model = build_mlp(X_tr.shape[1], n_classes, cfg.hidden, cfg.activation, cfg.batchnorm, cfg.dropout, cfg.l2)
    loss, opt = build_loss(cfg, n_classes), build_optimizer(cfg)
    opt.build(model.trainable_variables)
    run_epoch = _make_epoch_fn(model, opt, loss, X_fit, y_fit, w, cfg.batch_size, seed)
    evaluate = _make_eval_fn(model, loss)
    tr_args = (tf.constant(X_tr), tf.constant(y_tr), tf.constant(w_tr))
    va_args = (tf.constant(X_val), tf.constant(y_val), tf.constant(w_val))

    hist = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc", "train_f1", "val_f1", "lr")}
    best, best_weights, wait = np.inf, None, 0  # arrêt précoce
    lr_best, lr_wait = np.inf, 0  # réduction du taux d'apprentissage
    t0 = time.perf_counter()
    for epoch in range(cfg.max_epochs):
        run_epoch(tf.constant(epoch, tf.int32))
        for name, args, y in (("train", tr_args, y_tr), ("val", va_args, y_val)):
            l, pred = evaluate(*args)
            pred = pred.numpy()
            hist[f"{name}_loss"].append(float(l))
            hist[f"{name}_acc"].append(float((pred == y).mean()))
            hist[f"{name}_f1"].append(f1_macro_fast(y, pred, n_classes))
        hist["lr"].append(float(opt.learning_rate.numpy()))
        v = hist["val_loss"][-1]

        if cfg.reduce_lr:
            if v < lr_best - 1e-4:
                lr_best, lr_wait = v, 0
            else:
                lr_wait += 1
                if lr_wait >= 10:
                    opt.learning_rate.assign(max(float(opt.learning_rate.numpy()) * 0.5, 1e-5))
                    lr_wait = 0
        if v < best - ES_MIN_DELTA:
            best, wait = v, 0
            if cfg.early_stopping:
                best_weights = model.get_weights()
        else:
            wait += 1
            if cfg.early_stopping and wait >= cfg.patience:
                break
    elapsed = time.perf_counter() - t0
    if cfg.early_stopping and best_weights is not None:
        model.set_weights(best_weights)
    return TrainResult(model, hist, best_epoch_of(hist["val_loss"]), len(hist["val_loss"]), elapsed, n_params(model))


