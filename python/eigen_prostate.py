"""
EigenProstate — Implementare Python independenta (NumPy / Matplotlib)
Cursul 9: Pseudoinversa Moore-Penrose, PCA/SVD, Eigenfaces & Separare RMN Prostatica
Bibliografie:
  - Turk & Pentland (1991), "Face Recognition Using Eigenfaces", IEEE CVPR.
  - Prof. univ. Dr. Dragos-Patru Covei (2026), Cursul 9, CSIE.

Rulare:
  pip install -r python/requirements.txt
  python3 python/eigen_prostate.py
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

IMG_SIZE = 32
CLASSES = ["Benign (BPH)", "Inflamatie", "Malign (PCa)"]
SEQUENCES = ["T2", "DWI", "ADC", "DCE"]


def verify_moore_penrose(A: np.ndarray) -> Dict[str, float]:
    """Calculeaza A^+ prin SVD si verifica cele 4 conditii Penrose."""
    A_pinv = np.linalg.pinv(A)
    AAp = A @ A_pinv
    ApA = A_pinv @ A
    return {
        "c1_AApA_minus_A": float(np.linalg.norm(AAp @ A - A, "fro")),
        "c2_ApAAp_minus_Ap": float(np.linalg.norm(ApA @ A_pinv - A_pinv, "fro")),
        "c3_sym_AAp": float(np.linalg.norm(AAp.T - AAp, "fro")),
        "c4_sym_ApA": float(np.linalg.norm(ApA.T - ApA, "fro")),
    }


def make_grid(n: int = IMG_SIZE) -> Tuple[np.ndarray, np.ndarray]:
    lin = np.linspace(-1.0, 1.0, n)
    return np.meshgrid(lin, lin)


def generate_prostate_components(
    cls_idx: int,
    seed: int,
    noise_sigma: float = 0.03,
    infl_strength: float = 1.0,
    tumor_strength: float = 1.0,
    overlap: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Genereaza o sectiune RMN multiparametrica sintetica (T2, DWI, ADC, DCE)
    conform modelului aditiv A = I + H + E (Curs 9, slide 35).
    """
    rng = np.random.default_rng(seed)
    X, Y = make_grid(IMG_SIZE)

    # Anatomie prostatica de baza (TZ + PZ + capsula + uretra)
    capsule = ((X / 0.72) ** 2 + (Y / 0.58) ** 2)
    mask_gland = np.clip(1.0 / (1.0 + np.exp(18.0 * (capsule - 1.0))), 0.0, 1.0)
    mask_tz = np.exp(-(((X) / 0.42) ** 2 + ((Y + 0.06) / 0.34) ** 2) ** 2)
    mask_pz = np.clip(mask_gland - 0.85 * mask_tz, 0.0, 1.0)
    urethra = np.exp(-((X / 0.08) ** 2 + ((Y + 0.04) / 0.08) ** 2))

    # Pozitie aleatoare controlata pentru variabilitate intra-clasa
    dx = rng.uniform(-0.14, 0.14)
    dy = rng.uniform(-0.08, 0.08)
    side = -1.0 if (seed % 2 == 0) else 1.0

    # Hiperplazie benigna (TZ nodular, lin)
    bph_field = np.exp(-(((X - dx * 0.6) / 0.28) ** 2 + ((Y + 0.08 - dy * 0.4) / 0.22) ** 2))
    # Inflamatie (model difuz/cuneiform in zona periferica)
    infl_field = np.exp(-(((X - side * 0.30 - dx * 0.5) / 0.30) ** 2 + ((Y - 0.28 - dy * 0.4) / 0.18) ** 2)) * mask_pz
    # Tumora maligna (focala, compacta, in zona periferica)
    tumor_field = np.exp(-(((X - side * 0.28 + dx * 0.4) / 0.15) ** 2 + ((Y - 0.25 + dy * 0.3) / 0.13) ** 2)) * mask_pz

    # Semnale T2 (secventa principala)
    base_t2 = 0.12 + 0.68 * mask_pz + 0.38 * mask_tz - 0.22 * urethra
    I_t2 = np.zeros_like(base_t2)
    H_t2 = np.zeros_like(base_t2)

    if overlap:
        I_t2 = -0.26 * infl_strength * infl_field
        H_t2 = -0.44 * tumor_strength * tumor_field + 0.10 * bph_field
    elif cls_idx == 0:  # Benign BPH
        H_t2 = 0.18 * bph_field
    elif cls_idx == 1:  # Inflamatie
        I_t2 = -0.32 * infl_strength * infl_field
    else:  # Malign PCa
        H_t2 = -0.48 * tumor_strength * tumor_field

    E_t2 = rng.normal(0.0, noise_sigma, size=base_t2.shape)
    A_t2 = np.clip(base_t2 + I_t2 + H_t2 + E_t2, 0.0, 1.0)

    # Construire tensor 4-canal mpMRI: (H, W, 4) -> [T2, DWI, ADC, DCE]
    I_all = np.abs(I_t2)
    H_all = np.abs(H_t2)

    dwi = np.clip(0.10 + 0.18 * mask_gland + 0.35 * I_all + 0.95 * H_all + rng.normal(0, noise_sigma, base_t2.shape), 0, 1)
    adc = np.clip(0.15 + 0.68 * mask_pz + 0.45 * mask_tz - 0.32 * I_all - 0.85 * H_all + rng.normal(0, noise_sigma, base_t2.shape), 0, 1)
    dce = np.clip(0.08 + 0.22 * mask_gland + 0.55 * I_all + 0.72 * H_all + rng.normal(0, noise_sigma, base_t2.shape), 0, 1)

    tensor = np.stack([A_t2, dwi, adc, dce], axis=-1)
    return {
        "T2": A_t2,
        "I": I_t2,
        "H": H_t2,
        "E": E_t2,
        "tensor": tensor,
    }


@dataclass
class EigenProstateModel:
    mean_vec: np.ndarray
    Vt: np.ndarray
    singular_values: np.ndarray
    train_vectors: np.ndarray
    train_labels: np.ndarray

    @classmethod
    def fit(cls, images: np.ndarray, labels: np.ndarray) -> "EigenProstateModel":
        """Antreneaza modelul Eigenfaces (PCA via SVD) pe imaginile vectorizate."""
        X = images.reshape(len(images), -1)
        mean_vec = X.mean(axis=0)
        Xc = X - mean_vec
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        return cls(mean_vec=mean_vec, Vt=Vt, singular_values=S, train_vectors=X, train_labels=labels)

    def explained_variance_ratio(self) -> np.ndarray:
        s2 = self.singular_values ** 2
        return s2 / np.sum(s2)

    def project(self, x: np.ndarray, k: int) -> np.ndarray:
        Vk = self.Vt[:k].T  # (n, k), coloane ortonormale => Vk^+ = Vk^T
        return Vk.T @ (x - self.mean_vec)

    def reconstruct(self, x: np.ndarray, k: int) -> np.ndarray:
        Vk = self.Vt[:k].T
        z = Vk.T @ (x - self.mean_vec)
        return self.mean_vec + Vk @ z

    def predict(
        self,
        img: np.ndarray,
        k: int,
        theta_sub: float = 4.5,
        theta_id: float = 6.5,
    ) -> Tuple[str, float, float]:
        x = img.reshape(-1)
        Vk = self.Vt[:k].T
        z_train = (self.train_vectors - self.mean_vec) @ Vk
        z = Vk.T @ (x - self.mean_vec)
        x_hat = self.mean_vec + Vk @ z

        d_sub = float(np.linalg.norm(x - x_hat))
        dists = np.linalg.norm(z_train - z, axis=1)
        idx = int(np.argmin(dists))
        eps_min = float(dists[idx])

        if d_sub >= theta_sub:
            return "Non-Prostata / Artefact", d_sub, eps_min
        if eps_min >= theta_id:
            return "Caz Necunoscut (PIRADS 4)", d_sub, eps_min
        return CLASSES[int(self.train_labels[idx])], d_sub, eps_min


def robust_pca_ialm(A: np.ndarray, lam: float | None = None, tol: float = 1e-5, max_iter: int = 80) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Robust PCA via Inexact Augmented Lagrange Multipliers (IALM):
      min_{L, S} ||L||_* + lambda * ||S||_1  s.t.  A = L + S
    """
    m, n = A.shape
    if lam is None:
        lam = 1.0 / np.sqrt(max(m, n))

    L = np.zeros_like(A)
    S = np.zeros_like(A)
    norm_two = np.linalg.norm(A, 2)
    norm_inf = np.linalg.norm(A.ravel(), np.inf) / lam
    dual_norm = max(norm_two, norm_inf)
    Y = A / max(dual_norm, 1e-12)
    mu = 1.25 / max(norm_two, 1e-12)
    rho = 1.5
    norm_A = np.linalg.norm(A, "fro") + 1e-12

    res = 1.0
    for _ in range(max_iter):
        # Update L prin Singular Value Thresholding (SVT)
        temp_L = A - S + (1.0 / mu) * Y
        U, sigma, Vt = np.linalg.svd(temp_L, full_matrices=False)
        sigma_thr = np.maximum(sigma - 1.0 / mu, 0.0)
        L = (U * sigma_thr) @ Vt

        # Update S prin Soft Thresholding
        temp_S = A - L + (1.0 / mu) * Y
        tau = lam / mu
        S = np.sign(temp_S) * np.maximum(np.abs(temp_S) - tau, 0.0)

        # Dual update
        E = A - L - S
        Y = Y + mu * E
        res = float(np.linalg.norm(E, "fro") / norm_A)
        if res < tol:
            break
        mu = min(mu * rho, 1e7)

    return L, S, res


def nmf_lee_seung(A: np.ndarray, rank: int = 3, max_iter: int = 120, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """Factorizare nenegativa A ≈ W @ H cu update-uri multiplicative Lee-Seung."""
    rng = np.random.default_rng(seed)
    V = np.maximum(A, 0.0)
    m, n = V.shape
    W = rng.uniform(0.1, 1.0, size=(m, rank))
    H = rng.uniform(0.1, 1.0, size=(rank, n))
    eps = 1e-9

    for _ in range(max_iter):
        H *= (W.T @ V) / (W.T @ W @ H + eps)
        W *= (V @ H.T) / (W @ H @ H.T + eps)

    components = [np.outer(W[:, r], H[r, :]) for r in range(rank)]
    return W, H, components


def hosvd_mode3(tensor: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    HOSVD simplificat pe modul 3 (canale RMN: T2, DWI, ADC, DCE).
    Desfasoara tensorul X(H, W, 4) in matricea (4, H*W) si separa modurile.
    """
    h, w, c = tensor.shape
    unfolded = tensor.reshape(h * w, c).T  # (4, H*W)
    U, S, Vt = np.linalg.svd(unfolded, full_matrices=False)
    modes = [(U[:, i:i + 1] * S[i] @ Vt[i:i + 1, :]).T.reshape(h, w, c) for i in range(c)]
    return S, modes


def main() -> None:
    print("=== Verificare Moore-Penrose pe exemplele didactice (Curs 9) ===")
    A1 = np.array([[1.0, 0.0], [1.0, 1.0]])
    b1 = np.array([1.0, 0.0])
    A3 = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    b3 = np.array([2.0, 4.0])
    print("Exemplul 1 x+:", np.linalg.pinv(A1) @ b1, "(asteptat [1, -1])")
    print("Exemplul 3 x+:", np.linalg.pinv(A3) @ b3, "(asteptat [0, 2, 2])")
    print("Reziduuri Penrose A3:", verify_moore_penrose(A3))

    # Set antrenare: 24 cazuri (8 BPH, 8 Inflamatie, 8 Malign PCa)
    train_imgs, train_lbls = [], []
    for c in range(3):
        for i in range(8):
            sample = generate_prostate_components(c, seed=100 * c + i)
            train_imgs.append(sample["T2"])
            train_lbls.append(c)

    model = EigenProstateModel.fit(np.array(train_imgs), np.array(train_lbls))
    evr = model.explained_variance_ratio()
    cum = np.cumsum(evr)
    k95 = int(np.searchsorted(cum, 0.95) + 1)
    print(f"\n=== Eigen-Leziuni PCA/SVD ===")
    print(f"EVR top 5: {np.round(evr[:5] * 100, 2)}%")
    print(f"Prag 95% varianta atins la k = {k95}")

    # Test pe 9 cazuri nevazute
    correct = 0
    total = 0
    k_eval = min(8, len(train_imgs))
    for c in range(3):
        for i in range(3):
            sample = generate_prostate_components(c, seed=900 + 10 * c + i)
            pred, d_sub, eps_min = model.predict(sample["T2"], k=k_eval)
            ok = pred == CLASSES[c]
            correct += int(ok)
            total += 1
            print(f"  Test ({CLASSES[c]:12s}) -> {pred:24s} | d_sub={d_sub:.2f}, eps={eps_min:.2f}")
    print(f"Acuratete test (k={k_eval}): {correct}/{total} ({100.0 * correct / total:.1f}%)")

    # Separare A = I + H + E pe un caz PIRADS 4 suprapus
    pirads = generate_prostate_components(2, seed=2026, noise_sigma=0.025, overlap=True)
    L, S, res = robust_pca_ialm(pirads["T2"])
    W, H, nmf_parts = nmf_lee_seung(pirads["T2"], rank=3)
    s_mode3, _ = hosvd_mode3(pirads["tensor"])

    print(f"\n=== Separare RMN PIRADS 4 (A = I + H + E) ===")
    print(f"Robust PCA IALM reziduu relativ: {res:.2e} | ||L||_F={np.linalg.norm(L):.2f}, ||S||_0={(np.abs(S) > 1e-3).sum()}")
    print(f"NMF eroare relativa: {np.linalg.norm(pirads['T2'] - W @ H) / np.linalg.norm(pirads['T2']):.4f} | min(W)={W.min():.2e}, min(H)={H.min():.2e}")
    print(f"HOSVD valori singulare mod 3 (T2/DWI/ADC/DCE): {np.round(s_mode3, 3)}")

    # Optional: salvare figura daca matplotlib este instalat
    try:
        import matplotlib.pyplot as plt

        os.makedirs("python/outputs", exist_ok=True)
        fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
        axes[0].imshow(pirads["T2"], cmap="gray")
        axes[0].set_title("RMN Observat (A)")
        axes[1].imshow(L, cmap="gray")
        axes[1].set_title("RPCA Rang Redus (L)")
        axes[2].imshow(np.abs(S), cmap="inferno")
        axes[2].set_title("RPCA Raritate (|S|)")
        axes[3].imshow(nmf_parts[0], cmap="viridis")
        axes[3].set_title("NMF Comp. 1")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        out_path = "python/outputs/separare_pirads4.png"
        plt.savefig(out_path, dpi=150)
        print(f"Figura salvata in {out_path}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
