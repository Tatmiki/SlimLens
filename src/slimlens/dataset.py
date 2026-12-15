"""Leitura da base classificada, subconjunto balanceado, deduplicação e divisão.

A base é uma pasta com uma subpasta por classe (o nome da subpasta é o rótulo).
Toda a manipulação usa um ``DataFrame`` com uma linha por imagem:

``rel_path``  caminho relativo à raiz da base (separador ``/``)
``label``     classe (nome da subpasta)
``file_size`` tamanho do arquivo em bytes
``grupo``     grupo de quase-duplicatas (pHash); imagens do mesmo grupo
              ficam sempre do mesmo lado da divisão
``parte``     ``selecao_treino`` | ``selecao_valid`` | ``teste``
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
import pandas as pd

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

PARTS = ("selecao_treino", "selecao_valid", "teste")

ProgressFn = Callable[[float, str], None]


# ---------------------------------------------------------------------------
# Varredura e identificação da base
# ---------------------------------------------------------------------------
def scan_folder(root: str | Path) -> pd.DataFrame:
    """Lista as imagens de ``root/<classe>/...`` (recursivo dentro de cada classe)."""
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Pasta não encontrada: {root}")
    rows = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for f in sorted(class_dir.rglob("*")):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                rows.append((f.relative_to(root).as_posix(), class_dir.name, f.stat().st_size))
    if not rows:
        raise ValueError(f"Nenhuma imagem encontrada em subpastas de {root}")
    df = pd.DataFrame(rows, columns=["rel_path", "label", "file_size"])
    return df.sort_values("rel_path", kind="stable").reset_index(drop=True)


def file_list_hash(df: pd.DataFrame) -> str:
    """Hash SHA-256 da lista ordenada de pares (caminho relativo, tamanho)."""
    h = hashlib.sha256()
    for rel, size in sorted(zip(df["rel_path"], df["file_size"])):
        h.update(f"{rel}\t{int(size)}\n".encode("utf-8"))
    return h.hexdigest()


def content_sample_hash(root: str | Path, df: pd.DataFrame, n: int = 16, seed: int = 0) -> str:
    """Hash do conteúdo de uma amostra fixa de imagens (reforça a identificação)."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(df), size=min(n, len(df)), replace=False))
    h = hashlib.sha256()
    for i in idx:
        h.update((root / df["rel_path"].iloc[i]).read_bytes())
    return h.hexdigest()


def class_counts(df: pd.DataFrame) -> pd.Series:
    return df["label"].value_counts().sort_index()


# ---------------------------------------------------------------------------
# Leitura de imagens
# ---------------------------------------------------------------------------
def read_image(path: str | Path) -> np.ndarray:
    """Lê a imagem como ``uint8`` (2-D em cinza ou 3-D BGR), aceitando 16 bits e alfa."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return decode_image(data, name=str(path))


def decode_image(data: bytes | np.ndarray, name: str = "imagem") -> np.ndarray:
    """Decodifica bytes de imagem e normaliza para ``uint8`` cinza (2-D) ou BGR."""
    buf = np.frombuffer(data, np.uint8) if isinstance(data, (bytes, bytearray)) else data
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Não foi possível ler a imagem: {name}")
    if img.dtype == np.uint16:
        img = (img.astype(np.float32) / 257.0).round().astype(np.uint8)
    elif img.dtype != np.uint8:
        f = img.astype(np.float64)
        lo, hi = np.nanmin(f), np.nanmax(f)
        img = np.zeros(f.shape, np.uint8) if hi <= lo else ((f - lo) / (hi - lo) * 255).round().astype(np.uint8)
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif img.shape[2] == 1:
            img = img[:, :, 0]
    return img


def is_color_image(img: np.ndarray, tol: int = 2) -> bool:
    """3 canais e canais diferentes entre si."""
    if img.ndim != 3:
        return False
    b, g, r = (img[:, :, i].astype(np.int16) for i in range(3))
    return bool(max(np.abs(b - g).max(), np.abs(b - r).max()) > tol)


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return img
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def prepare_image(path: str | Path, size: tuple[int, int] = (256, 256), color: bool = False) -> np.ndarray:
    """Pré-processamento comum: cinza 8 bits (ou BGR, para bases coloridas) e
    redimensionamento para ``size`` (largura, altura) com interpolação de área."""
    return prepare_array(read_image(path), size, color)


def prepare_array(img: np.ndarray, size: tuple[int, int] = (256, 256), color: bool = False) -> np.ndarray:
    img = to_bgr(img) if color else to_gray(img)
    w, h = int(size[0]), int(size[1])
    if img.shape[1] != w or img.shape[0] != h:
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img)


def detect_color_dataset(root: str | Path, df: pd.DataFrame, n: int = 30, seed: int = 0) -> bool:
    """A base é colorida se a maioria de uma amostra tem 3 canais diferentes entre si."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), size=min(n, len(df)), replace=False)
    votes = [is_color_image(read_image(root / df["rel_path"].iloc[i])) for i in idx]
    return float(np.mean(votes)) > 0.5


# ---------------------------------------------------------------------------
# Subconjunto balanceado
# ---------------------------------------------------------------------------
def balanced_subset(df: pd.DataFrame, per_class: int | None, seed: int) -> pd.DataFrame:
    """Amostra até ``per_class`` imagens de cada classe (todas, se a classe for menor)."""
    if not per_class:
        return df.reset_index(drop=True)
    parts = []
    for i, (_, g) in enumerate(df.groupby("label", sort=True)):
        n = min(per_class, len(g))
        parts.append(g.sample(n=n, random_state=seed + i) if n < len(g) else g)
    return pd.concat(parts).sort_values("rel_path", kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Quase-duplicatas (pHash)
# ---------------------------------------------------------------------------
def _phash_one(path: str) -> int:
    import imagehash
    from PIL import Image

    img = read_image(path)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h = imagehash.phash(Image.fromarray(img))
    bits = h.hash.flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def compute_phashes(root: str | Path, rel_paths: Iterable[str], n_jobs: int = -1) -> np.ndarray:
    from joblib import Parallel, delayed

    root = Path(root)
    paths = [str(root / p) for p in rel_paths]
    hashes = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(_phash_one)(p) for p in paths)
    return np.array(hashes, dtype=np.uint64)


def _popcount64(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


def group_near_duplicates(hashes: np.ndarray, hamming_max: int = 2, chunk: int = 2048) -> np.ndarray:
    """Agrupa (união-busca) as imagens cujos pHash diferem em até ``hamming_max`` bits."""
    n = len(hashes)
    parent = np.arange(n)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    hashes = np.asarray(hashes, dtype=np.uint64)
    for s in range(0, n, chunk):
        block = hashes[s : s + chunk]
        dist = _popcount64(block[:, None] ^ hashes[None, :])
        ii, jj = np.nonzero(dist <= hamming_max)
        ii = ii + s
        mask = jj > ii
        for a, b in zip(ii[mask], jj[mask]):
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(n)])
    _, groups = np.unique(roots, return_inverse=True)
    return groups.astype(np.int64)


# ---------------------------------------------------------------------------
# Divisão estratificada por grupos
# ---------------------------------------------------------------------------
def _group_split(group_ids: np.ndarray, group_labels: np.ndarray, train_size: float, seed: int):
    from sklearn.model_selection import StratifiedShuffleSplit, ShuffleSplit

    counts = pd.Series(group_labels).value_counts()
    if counts.min() >= 2:
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=train_size, random_state=seed)
        tr, te = next(splitter.split(group_ids, group_labels))
    else:  # alguma classe com um único grupo: estratificação impossível
        splitter = ShuffleSplit(n_splits=1, train_size=train_size, random_state=seed)
        tr, te = next(splitter.split(group_ids))
    return group_ids[tr], group_ids[te]


def split_dataset(
    df: pd.DataFrame,
    seed: int = 42,
    selection: float = 0.6,
    selection_valid: float = 0.25,
) -> pd.DataFrame:
    """Divide em seleção-treino / seleção-validação / teste, estratificando por classe.

    A unidade de sorteio é o grupo de quase-duplicatas (coluna ``grupo``; se
    ausente, cada imagem é um grupo), cujo rótulo é a classe mais frequente nele.
    """
    df = df.copy()
    if "grupo" not in df:
        df["grupo"] = np.arange(len(df))
    g = df.groupby("grupo")["label"].agg(lambda s: s.value_counts().index[0])
    gid, glab = g.index.to_numpy(), g.to_numpy()

    sel_g, test_g = _group_split(gid, glab, selection, seed)
    sel_lab = g.loc[sel_g].to_numpy()
    tr_g, va_g = _group_split(sel_g, sel_lab, 1.0 - selection_valid, seed + 1)

    part = pd.Series("teste", index=gid)
    part.loc[tr_g] = "selecao_treino"
    part.loc[va_g] = "selecao_valid"
    df["parte"] = df["grupo"].map(part)
    return df


def save_split(df: pd.DataFrame, path: str | Path) -> None:
    cols = [c for c in ("rel_path", "label", "file_size", "grupo", "parte") if c in df]
    df[cols].to_csv(path, index=False)


def load_split(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"rel_path": str, "label": str, "parte": str})
    missing = {"rel_path", "label", "parte"} - set(df.columns)
    if missing:
        raise ValueError(f"split.csv sem as colunas: {sorted(missing)}")
    bad = set(df["parte"]) - set(PARTS)
    if bad:
        raise ValueError(f"split.csv com partes desconhecidas: {sorted(bad)}")
    return df


def prepare_dataset(
    root: str | Path,
    *,
    per_class: int | None = 1000,
    dedup: bool = True,
    hamming_max: int = 2,
    seed: int = 42,
    selection: float = 0.6,
    selection_valid: float = 0.25,
    n_jobs: int = -1,
    scanned: pd.DataFrame | None = None,
    progress: ProgressFn | None = None,
) -> pd.DataFrame:
    """Varre, amostra, deduplica e divide a base. Devolve o DataFrame de trabalho."""
    say = progress or (lambda *_: None)
    say(0.0, "Lendo a pasta")
    full = scanned if scanned is not None else scan_folder(root)
    df = balanced_subset(full, per_class, seed)
    if dedup:
        say(0.2, f"Calculando pHash de {len(df)} imagens")
        hashes = compute_phashes(root, df["rel_path"], n_jobs=n_jobs)
        say(0.8, "Agrupando quase-duplicatas")
        df["grupo"] = group_near_duplicates(hashes, hamming_max)
    else:
        df["grupo"] = np.arange(len(df))
    say(0.9, "Dividindo")
    df = split_dataset(df, seed, selection, selection_valid)
    say(1.0, "Pronto")
    return df.reset_index(drop=True)


def apply_split(scanned: pd.DataFrame, split_df: pd.DataFrame) -> pd.DataFrame:
    """Usa uma divisão gravada (``split.csv``) sobre a base atual.

    Levanta ``ValueError`` se algum arquivo do split não existir na base.
    """
    present = set(scanned["rel_path"])
    missing = [p for p in split_df["rel_path"] if p not in present]
    if missing:
        raise ValueError(f"{len(missing)} arquivo(s) do split.csv não existem na base (ex.: {missing[0]})")
    df = split_df.copy()
    sizes = scanned.set_index("rel_path")["file_size"]
    df["file_size"] = df["rel_path"].map(sizes).astype(np.int64)
    if "grupo" not in df:
        df["grupo"] = np.arange(len(df))
    return df.reset_index(drop=True)
