"""Directional activation geometry: whitening, multi-layer fusion, sense indexing,
nuance-axis steering, and cloze bridging.

All operations here are pure linear algebra on middle-layer hidden states.
No autoregressive token generation or language-modeling logits are used.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

WhiteningMode = Literal["none", "center", "all_but_top", "zca"]


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalization for 1D or 2D float arrays."""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


class WhiteningTransform:
    """Remove anisotropy from transformer middle-layer hidden states.

    Transformer activations typically occupy a narrow cone in R^d, causing raw
    cosine similarity between unrelated words to hover around 0.5-0.8. Centering
    and removing dominant principal components ('all_but_top', Mu & Viswanath 2018)
    or regularized ZCA whitening restores isotropic directional geometry.
    """

    def __init__(
        self,
        mode: WhiteningMode = "all_but_top",
        drop_top_k: int = 5,
        zca_eps: float = 1e-2,
    ) -> None:
        self.mode = mode
        self.drop_top_k = drop_top_k
        self.zca_eps = zca_eps
        self.mean_: np.ndarray | None = None
        self.proj_: np.ndarray | None = None  # (d, d) linear transform applied after centering

    def fit(self, activations: np.ndarray) -> WhiteningTransform:
        x = np.asarray(activations, dtype=np.float64)
        d = x.shape[1]
        if self.mode == "none":
            self.mean_ = np.zeros(d, dtype=np.float32)
            self.proj_ = None
            return self

        mean = x.mean(axis=0)
        xc = x - mean
        self.mean_ = mean.astype(np.float32)

        if self.mode == "center":
            self.proj_ = None
            return self

        cov = (xc.T @ xc) / max(len(xc) - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        if self.mode == "all_but_top":
            k = min(self.drop_top_k, d - 1)
            top_v = eigvecs[:, :k]
            proj = np.eye(d, dtype=np.float64) - top_v @ top_v.T
            self.proj_ = proj.astype(np.float32)
        elif self.mode == "zca":
            scale = float(np.mean(eigvals)) * self.zca_eps + 1e-6
            inv_sqrt = 1.0 / np.sqrt(eigvals + scale)
            proj = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
            self.proj_ = proj.astype(np.float32)
        else:
            raise ValueError(f"Unknown whitening mode: {self.mode}")

        return self

    def transform(self, activations: np.ndarray) -> np.ndarray:
        x = np.asarray(activations, dtype=np.float32)
        if self.mode == "none":
            return l2_normalize(x)
        assert self.mean_ is not None, "WhiteningTransform must be fit before transform()"
        xc = x - self.mean_
        if self.proj_ is not None:
            xc = xc @ self.proj_.T
        return l2_normalize(xc)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "mode": np.array(self.mode),
            "drop_top_k": np.array(self.drop_top_k, dtype=np.int32),
            "zca_eps": np.array(self.zca_eps, dtype=np.float32),
            "mean": self.mean_ if self.mean_ is not None else np.array([], dtype=np.float32),
            "has_proj": np.array(self.proj_ is not None, dtype=np.bool_),
        }
        if self.proj_ is not None:
            arrays["proj"] = self.proj_.astype(np.float32)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> WhiteningTransform:
        data = np.load(path, allow_pickle=False)
        obj = cls(
            mode=str(data["mode"].item()),  # type: ignore[arg-type]
            drop_top_k=int(data["drop_top_k"].item()),
            zca_eps=float(data["zca_eps"].item()),
        )
        mean = data["mean"]
        obj.mean_ = mean.astype(np.float32) if mean.size > 0 else None
        obj.proj_ = data["proj"].astype(np.float32) if bool(data["has_proj"].item()) else None
        return obj


class FusedLayerTransform:
    """Whiten and fuse multiple transformer layers into one unit-normalized semantic space.

    When layers L_1..L_m are individually whitened to unit norm and concatenated with
    weights `sqrt(w_i)` (where sum(w_i) == 1), the cosine similarity between two fused
    vectors equals the exact weighted average of their per-layer cosine similarities:
        cos(fused(a), fused(b)) = sum_i w_i * cos(v_i(a), v_i(b)).

    This allows combining an early-lexical layer (e.g., L08) with a deep contextual/
    metaphorical middle layer (e.g., L13) in one single forward pass and one dot product.
    """

    def __init__(
        self,
        layers: Sequence[int],
        weights: Sequence[float],
        modes: Sequence[WhiteningMode] | WhiteningMode = "center",
        drop_top_k: int = 5,
    ) -> None:
        if len(layers) != len(weights) or len(layers) == 0:
            raise ValueError("layers and weights must have equal non-zero length")
        w_arr = np.asarray(weights, dtype=np.float32)
        if np.any(w_arr <= 0):
            raise ValueError("weights must be strictly positive")
        w_arr = w_arr / w_arr.sum()

        self.layers = tuple(int(l) for l in layers)
        self.weights = tuple(float(w) for w in w_arr)
        mode_list = [modes] * len(layers) if isinstance(modes, str) else list(modes)
        self.whiteners: dict[int, WhiteningTransform] = {
            lyr: WhiteningTransform(mode=m, drop_top_k=drop_top_k)
            for lyr, m in zip(self.layers, mode_list)
        }

    def fit(self, activations_by_layer: dict[int, np.ndarray]) -> FusedLayerTransform:
        for lyr in self.layers:
            self.whiteners[lyr].fit(activations_by_layer[lyr])
        return self

    def transform(self, activations_by_layer: dict[int, np.ndarray]) -> np.ndarray:
        parts: list[np.ndarray] = []
        for lyr, w in zip(self.layers, self.weights):
            v = self.whiteners[lyr].transform(activations_by_layer[lyr])
            parts.append(v * float(np.sqrt(w)))
        fused = np.concatenate(parts, axis=-1)
        return l2_normalize(fused)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        meta = {"layers": list(self.layers), "weights": list(self.weights)}
        (directory / "fusion_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        for lyr in self.layers:
            self.whiteners[lyr].save(directory / f"whitening_L{lyr}.npz")

    @classmethod
    def load(cls, directory: Path) -> FusedLayerTransform:
        meta = json.loads((directory / "fusion_meta.json").read_text(encoding="utf-8"))
        obj = cls(layers=meta["layers"], weights=meta["weights"])
        obj.whiteners = {
            int(lyr): WhiteningTransform.load(directory / f"whitening_L{lyr}.npz")
            for lyr in obj.layers
        }
        return obj


@dataclass(frozen=True)
class SearchResult:
    """A single neighbor returned from directional semantic search."""

    lemma: str
    score: float
    pos_tags: tuple[str, ...]
    sense_index: int


class DirectionalSenseIndex:
    """In-memory sense-aware directional cosine index over curated English lemmas.

    Each lemma may have 1..K contextual sense centroids (e.g., 'bank' finance vs
    'bank' river). At query time we compute cosine similarity against all sense
    centroids and keep each lemma's best-matching contextual sense.
    """

    def __init__(
        self,
        vectors: np.ndarray,
        lemmas: list[str],
        pos_tags: list[tuple[str, ...]],
        sense_indices: list[int],
    ) -> None:
        self.vectors = l2_normalize(vectors).astype(np.float32)
        self.lemmas = lemmas
        self.pos_tags = pos_tags
        self.sense_indices = sense_indices
        # Precompute lemma -> centroid row indices for O(1) vibe-hint / nuance lookups
        self._lemma_to_rows: dict[str, list[int]] = {}
        for row_i, lm in enumerate(self.lemmas):
            self._lemma_to_rows.setdefault(lm, []).append(row_i)

    def get_lemma_vector(self, lemma: str) -> np.ndarray | None:
        """Return the unit-normalized mean vector for `lemma` across its indexed senses."""
        rows = self._lemma_to_rows.get(lemma.lower())
        if not rows:
            return None
        if len(rows) == 1:
            return self.vectors[rows[0]]
        return l2_normalize(self.vectors[rows].mean(axis=0))

    @staticmethod
    def _spherical_kmeans(mat: np.ndarray, k: int, n_iters: int = 12, seed: int = 42) -> np.ndarray:
        """Fast pure-NumPy spherical k-means on L2-normalized rows."""
        n = mat.shape[0]
        rng = np.random.default_rng(seed)
        centers = np.empty((k, mat.shape[1]), dtype=np.float32)
        first = int(rng.integers(0, n))
        centers[0] = mat[first]
        for c in range(1, k):
            sims = mat @ centers[:c].T
            next_idx = int(np.argmin(sims.max(axis=1)))
            centers[c] = mat[next_idx]

        labels = np.zeros(n, dtype=np.int32)
        for _ in range(n_iters):
            new_labels = np.argmax(mat @ centers.T, axis=1).astype(np.int32)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c in range(k):
                mask = labels == c
                if np.any(mask):
                    centers[c] = l2_normalize(mat[mask].mean(axis=0))
        return labels

    @classmethod
    def from_whitened_occurrences(
        cls,
        lemma_to_whitened: dict[str, list[np.ndarray]],
        lemma_to_pos: dict[str, tuple[str, ...]],
        max_senses_per_word: int = 3,
        min_occurrences_for_split: int = 6,
    ) -> DirectionalSenseIndex:
        """Build sense centroids per lemma from already-whitened/fused unit vectors."""
        centroid_vecs: list[np.ndarray] = []
        centroid_lemmas: list[str] = []
        centroid_pos: list[tuple[str, ...]] = []
        centroid_sense_idx: list[int] = []

        for lemma, vec_list in lemma_to_whitened.items():
            mat = l2_normalize(np.stack(vec_list, axis=0))
            n = len(mat)
            pos_tuple = lemma_to_pos.get(lemma, ())
            if n < min_occurrences_for_split or max_senses_per_word <= 1:
                centroid = l2_normalize(mat.mean(axis=0))
                centroid_vecs.append(centroid)
                centroid_lemmas.append(lemma)
                centroid_pos.append(pos_tuple)
                centroid_sense_idx.append(0)
            else:
                k = min(max_senses_per_word, max(2, n // 5))
                labels = cls._spherical_kmeans(mat, k=k)
                for c_idx in range(k):
                    mask = labels == c_idx
                    if not np.any(mask):
                        continue
                    centroid = l2_normalize(mat[mask].mean(axis=0))
                    centroid_vecs.append(centroid)
                    centroid_lemmas.append(lemma)
                    centroid_pos.append(pos_tuple)
                    centroid_sense_idx.append(c_idx)

        return cls(
            vectors=np.stack(centroid_vecs, axis=0),
            lemmas=centroid_lemmas,
            pos_tags=centroid_pos,
            sense_indices=centroid_sense_idx,
        )

    @classmethod
    def from_word_occurrences(
        cls,
        lemma_to_vecs: dict[str, list[np.ndarray]],
        lemma_to_pos: dict[str, tuple[str, ...]],
        whitener: WhiteningTransform,
        max_senses_per_word: int = 3,
        min_occurrences_for_split: int = 6,
    ) -> DirectionalSenseIndex:
        """Build sense centroids per lemma in whitened activation space."""
        all_lemmas_order: list[str] = []
        counts: list[int] = []
        raw_chunks: list[np.ndarray] = []
        for lemma, raw_list in lemma_to_vecs.items():
            all_lemmas_order.append(lemma)
            counts.append(len(raw_list))
            raw_chunks.append(np.stack(raw_list, axis=0))

        all_whitened = whitener.transform(np.concatenate(raw_chunks, axis=0))
        grouped: dict[str, list[np.ndarray]] = {}
        cursor = 0
        for lemma, n in zip(all_lemmas_order, counts):
            grouped[lemma] = [all_whitened[i] for i in range(cursor, cursor + n)]
            cursor += n

        return cls.from_whitened_occurrences(
            lemma_to_whitened=grouped,
            lemma_to_pos=lemma_to_pos,
            max_senses_per_word=max_senses_per_word,
            min_occurrences_for_split=min_occurrences_for_split,
        )

    def save(self, directory: Path) -> None:
        """Persist sense vectors in compact FP16 + JSON metadata."""
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors.astype(np.float16))
        meta = {
            "lemmas": self.lemmas,
            "pos_tags": [list(p) for p in self.pos_tags],
            "sense_indices": self.sense_indices,
        }
        (directory / "sense_meta.json").write_text(
            json.dumps(meta, separators=(",", ":")), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> DirectionalSenseIndex:
        """Load FP16 sense vectors into normalized float32 runtime matrix."""
        vectors = np.load(directory / "vectors.npy").astype(np.float32)
        meta = json.loads((directory / "sense_meta.json").read_text(encoding="utf-8"))
        return cls(
            vectors=vectors,
            lemmas=meta["lemmas"],
            pos_tags=[tuple(p) for p in meta["pos_tags"]],
            sense_indices=meta["sense_indices"],
        )

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = 15,
        exclude_lemmas: set[str] | None = None,
        required_pos: str | None = None,
        allowed_lemmas: set[str] | None = None,
        mmr_lambda: float | None = None,
    ) -> list[SearchResult]:
        """Find nearest words by directional cosine similarity.

        Args:
            query_vec: Whitened/fused L2-normalized query vector of shape (d,).
            top_k: Number of unique lemmas to return.
            exclude_lemmas: Lemmas to exclude (target word itself + optional antonyms).
            required_pos: Optional WordNet POS filter ('n', 'v', 'a', 'r').
            allowed_lemmas: Optional subset filter (e.g., rarity tier filter).
            mmr_lambda: If set in (0, 1), diversify results via Maximal Marginal Relevance.
        """
        q = l2_normalize(query_vec).reshape(-1)
        scores = self.vectors @ q  # (N,)

        candidate_pool = min(len(scores), max(top_k * 20, 400))
        top_idx = np.argpartition(scores, -candidate_pool)[-candidate_pool:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

        best_by_lemma: dict[str, tuple[float, int]] = {}
        for idx in top_idx:
            lemma = self.lemmas[idx]
            if exclude_lemmas and lemma in exclude_lemmas:
                continue
            if allowed_lemmas is not None and lemma not in allowed_lemmas:
                continue
            if required_pos and required_pos not in self.pos_tags[idx]:
                continue
            if lemma not in best_by_lemma:
                best_by_lemma[lemma] = (float(scores[idx]), int(idx))
                if mmr_lambda is None and len(best_by_lemma) >= top_k:
                    break

        if mmr_lambda is None or len(best_by_lemma) <= 1:
            ordered = sorted(best_by_lemma.items(), key=lambda kv: kv[1][0], reverse=True)[:top_k]
            return [
                SearchResult(
                    lemma=lemma,
                    score=score,
                    pos_tags=self.pos_tags[idx],
                    sense_index=self.sense_indices[idx],
                )
                for lemma, (score, idx) in ordered
            ]

        pool = list(best_by_lemma.items())[: max(top_k * 4, 40)]
        selected_items: list[tuple[str, float, int]] = []
        selected_vecs: list[np.ndarray] = []

        while pool and len(selected_items) < top_k:
            best_mmr = -1e9
            best_pos = 0
            for pos_i, (lemma, (rel, idx)) in enumerate(pool):
                if not selected_vecs:
                    mmr = rel
                else:
                    red = max(float(self.vectors[idx] @ sv) for sv in selected_vecs)
                    mmr = mmr_lambda * rel - (1.0 - mmr_lambda) * red
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_pos = pos_i
            lemma, (rel, idx) = pool.pop(best_pos)
            selected_items.append((lemma, rel, idx))
            selected_vecs.append(self.vectors[idx])

        return [
            SearchResult(
                lemma=lemma,
                score=rel,
                pos_tags=self.pos_tags[idx],
                sense_index=self.sense_indices[idx],
            )
            for lemma, rel, idx in selected_items
        ]


# Standard English dictionary contrast pairs for directional nuance steering
DEFAULT_NUANCE_PAIRS: dict[str, tuple[tuple[str, str], ...]] = {
    # +1.0 = Formal / Literary, -1.0 = Casual / Plain
    "register": (
        ("commence", "begin"),
        ("terminate", "end"),
        ("assist", "help"),
        ("inquire", "ask"),
        ("purchase", "buy"),
        ("reside", "live"),
        ("obtain", "get"),
        ("depart", "leave"),
        ("comprehend", "understand"),
        ("demonstrate", "show"),
        ("construct", "build"),
        ("utilize", "use"),
        ("inform", "tell"),
        ("consume", "eat"),
        ("require", "need"),
        ("possess", "own"),
        ("conceal", "hide"),
        ("endeavor", "try"),
        ("perceive", "see"),
        ("diminish", "shrink"),
        ("abundant", "plenty"),
        ("rapid", "fast"),
        ("enormous", "huge"),
        ("ancient", "old"),
        ("wealthy", "rich"),
        ("impoverished", "poor"),
        ("beverage", "drink"),
        ("residence", "home"),
        ("physician", "doctor"),
        ("attire", "clothes"),
    ),
    # +1.0 = Intense / Vivid, -1.0 = Mild / Understated
    "intensity": (
        ("furious", "annoyed"),
        ("terrified", "nervous"),
        ("ecstatic", "pleased"),
        ("devastated", "sad"),
        ("freezing", "cool"),
        ("scorching", "warm"),
        ("starving", "hungry"),
        ("exhausted", "tired"),
        ("enormous", "large"),
        ("tiny", "small"),
        ("brilliant", "bright"),
        ("shriek", "speak"),
        ("sprint", "walk"),
        ("shatter", "break"),
        ("soak", "wet"),
        ("adore", "like"),
        ("despise", "dislike"),
        ("astonishing", "surprising"),
        ("agony", "pain"),
        ("catastrophe", "problem"),
        ("blazing", "lit"),
        ("torrent", "stream"),
        ("tempest", "breeze"),
        ("ferocious", "fierce"),
        ("immense", "big"),
        ("ghastly", "unpleasant"),
    ),
    # +1.0 = Positive / Warm Connotation, -1.0 = Negative / Harsh Connotation
    "connotation": (
        ("resolute", "stubborn"),
        ("thrifty", "stingy"),
        ("confident", "arrogant"),
        ("curious", "nosy"),
        ("slender", "skinny"),
        ("youthful", "immature"),
        ("candid", "blunt"),
        ("fragrance", "stench"),
        ("relaxed", "lazy"),
        ("meticulous", "fussy"),
        ("cautious", "cowardly"),
        ("humble", "meek"),
        ("proud", "vain"),
        ("clever", "cunning"),
        ("eccentric", "weird"),
        ("daring", "reckless"),
        ("serene", "dull"),
        ("classic", "outdated"),
        ("gentle", "weak"),
        ("firm", "rigid"),
        ("warm", "harsh"),
        ("generous", "greedy"),
        ("graceful", "clumsy"),
        ("radiant", "gloomy"),
    ),
}


class NuanceAxes:
    """Linear semantic steering directions in middle-layer activation space.

    Allows writers to nudge a query vector along interpretable axes (register,
    intensity, connotation) via `norm(q + sum_a alpha_a * axis_a)` with zero
    token generation.
    """

    def __init__(self, axes: dict[str, np.ndarray]) -> None:
        self.axes: dict[str, np.ndarray] = {
            name: l2_normalize(vec).reshape(-1).astype(np.float32) for name, vec in axes.items()
        }

    @classmethod
    def fit_from_index(
        cls,
        index: DirectionalSenseIndex,
        contrast_pairs: dict[str, tuple[tuple[str, str], ...]] = DEFAULT_NUANCE_PAIRS,
    ) -> NuanceAxes:
        """Compute each axis as the normalized mean difference over curated word pairs."""
        axes: dict[str, np.ndarray] = {}
        for axis_name, pairs in contrast_pairs.items():
            diffs: list[np.ndarray] = []
            for pos_word, neg_word in pairs:
                vp = index.get_lemma_vector(pos_word)
                vn = index.get_lemma_vector(neg_word)
                if vp is not None and vn is not None:
                    diffs.append(vp - vn)
            if diffs:
                mean_diff = np.mean(np.stack(diffs, axis=0), axis=0)
                axes[axis_name] = l2_normalize(mean_diff).reshape(-1)
        return cls(axes)

    def steer(self, query_vec: np.ndarray, steering: dict[str, float]) -> np.ndarray:
        """Apply linear directional steering to a unit-normalized query vector."""
        q = l2_normalize(query_vec).reshape(-1).copy()
        for axis_name, strength in steering.items():
            if not strength or axis_name not in self.axes:
                continue
            q = q + float(strength) * self.axes[axis_name]
        return l2_normalize(q)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.axes)

    @classmethod
    def load(cls, path: Path) -> NuanceAxes:
        data = np.load(path, allow_pickle=False)
        return cls({k: data[k].astype(np.float32) for k in data.files})


class ClozeBridge:
    """Closed-form affine ridge map from blank-cursor space to observed-word space.

    Given middle-layer activations `X` extracted at a blank slot (e.g., at `[MASK]`
    in ModernBERT-large) and ground-truth observed-word activations `Y` (already
    whitened), learns an affine map `Y_hat = X @ W + b` via closed-form ridge
    regression with automatic regularization selection on a validation split.
    """

    def __init__(self, alphas: tuple[float, ...] = (1e-1, 1.0, 10.0, 100.0, 1000.0)) -> None:
        self.alphas = alphas
        self.weight_: np.ndarray | None = None  # (d, d)
        self.bias_: np.ndarray | None = None  # (d,)
        self.best_alpha_: float = 10.0
        self.val_cosine_: float = 0.0

    def fit(
        self,
        x_blank: np.ndarray,
        y_word: np.ndarray,
        val_fraction: float = 0.1,
    ) -> ClozeBridge:
        x = np.asarray(x_blank, dtype=np.float64)
        y = l2_normalize(y_word).astype(np.float64)

        n = len(x)
        n_val = max(1, int(n * val_fraction))
        x_tr, x_va = x[:-n_val], x[-n_val:]
        y_tr, y_va = y[:-n_val], y[-n_val:]

        x_mean = x_tr.mean(axis=0)
        y_mean = y_tr.mean(axis=0)
        xc_tr = x_tr - x_mean
        yc_tr = y_tr - y_mean

        d = x.shape[1]
        xtx = xc_tr.T @ xc_tr
        xty = xc_tr.T @ yc_tr
        eye = np.eye(d, dtype=np.float64)

        best_cos = -1e9
        best_alpha = self.alphas[0]
        for alpha in self.alphas:
            reg = alpha * (len(x_tr) / 1000.0)
            w = np.linalg.solve(xtx + reg * eye, xty)
            b = y_mean - x_mean @ w
            pred = l2_normalize(x_va @ w + b)
            cos = float(np.mean(np.sum(pred * y_va, axis=1)))
            if cos > best_cos:
                best_cos = cos
                best_alpha = alpha

        x_mean_all = x.mean(axis=0)
        y_mean_all = y.mean(axis=0)
        xc_all = x - x_mean_all
        yc_all = y - y_mean_all
        reg_all = best_alpha * (len(x) / 1000.0)
        w_all = np.linalg.solve(xc_all.T @ xc_all + reg_all * eye, xc_all.T @ yc_all)
        b_all = y_mean_all - x_mean_all @ w_all

        self.weight_ = w_all.astype(np.float32)
        self.bias_ = b_all.astype(np.float32)
        self.best_alpha_ = float(best_alpha)
        self.val_cosine_ = float(best_cos)
        return self

    def project(self, x_blank: np.ndarray) -> np.ndarray:
        assert self.weight_ is not None and self.bias_ is not None, "ClozeBridge not fit yet"
        x = np.asarray(x_blank, dtype=np.float32)
        return l2_normalize(x @ self.weight_ + self.bias_)

    def save(self, path: Path) -> None:
        assert self.weight_ is not None and self.bias_ is not None
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            weight=self.weight_.astype(np.float32),
            bias=self.bias_.astype(np.float32),
            best_alpha=np.array(self.best_alpha_, dtype=np.float32),
            val_cosine=np.array(self.val_cosine_, dtype=np.float32),
        )

    @classmethod
    def load(cls, path: Path) -> ClozeBridge:
        data = np.load(path, allow_pickle=False)
        obj = cls()
        obj.weight_ = data["weight"].astype(np.float32)
        obj.bias_ = data["bias"].astype(np.float32)
        obj.best_alpha_ = float(data["best_alpha"].item())
        obj.val_cosine_ = float(data["val_cosine"].item())
        return obj
