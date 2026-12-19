# EigenProstate — Separarea Matematică și Clasificarea Leziunilor Prostatice RMN (PIRADS 4)

> **Disciplină:** Algebră Liniară pentru Inteligență Artificială — Cursul 9 (*Pseudoinversa Moore–Penrose, PCA/SVD și Recunoașterea Facială Eigenfaces*)  
> **Bibliografie principală:**
> 1. M. A. Turk & A. P. Pentland, *"Face Recognition Using Eigenfaces"*, IEEE CVPR, 1991.
> 2. Prof. univ. Dr. Dragoș-Pătru Covei, *"Cursul 9: Pseudoinversa Moore–Penrose, Analiza Componentelor Principale (PCA) și Recunoașterea Facială (Eigenfaces) — Temă de Cercetare: Separarea Semnalelor RMN Prostatice"*, CSIE, 2026.

---

## 1. Obiectivul Proiectului

Proiectul transpune riguros algoritmul **Eigenfaces (Turk & Pentland, 1991)** și formularea matricială bazată pe **Pseudoinversa Moore–Penrose & Descompunerea în Valori Singulare (SVD)** în problema de cercetare propusă la finalul Cursului 9:

> **„Separarea matematică a proceselor inflamatorii și a leziunilor prostatice suspecte (hiperplazie benignă / cancer) în imagistica RMN multiparametrică folosind descompuneri de rang redus, SVD și metode tensoriale.”**

Repository-ul conține **două implementări complete și echivalente matematic**:
1. **Aplicație web interactivă (TypeScript / React / Canvas)** — permite explorarea în timp real a subspațiului propriu (*Eigen-leziuni*), a valorilor singulare, a planului de decizie tripartit Turk & Pentland, a separării `A = I + H + E` și încărcarea directă a unor imagini RMN reale (PNG/JPG grayscale).
2. **Script Python independent (`python/eigen_prostate.py`)** — implementare reproducibilă în NumPy/Matplotlib pentru rulare locală, verificare numerică și generare de figuri pentru lucrarea teoretică PDF.

---

## 2. Formularea Matematică Implementată

### 2.1. Pseudoinversa Moore–Penrose ($A^+$) și Proiecția Ortogonală
Pentru orice matrice $A \in \mathcal{M}_{m \times n}(\mathbb{R})$ cu SVD $A = U\Sigma V^T$, pseudoinversa unică este $A^+ = V\Sigma^+ U^T$ și satisface simultan cele 4 condiții Penrose:
$$AA^+A = A, \quad A^+AA^+ = A^+, \quad (AA^+)^T = AA^+, \quad (A^+A)^T = A^+A.$$

În subspațiul propriu generat de primele $k$ coloane ortonormale ale lui $V_k \in \mathcal{M}_{n \times k}(\mathbb{R})$ ($V_k^T V_k = I_k$), soluția optimă în sensul celor mai mici pătrate pentru aproximarea unei secțiuni centrate $\phi = x - \mu$ este exact proiecția ortogonală:
$$z^+ = V_k^+ \phi = (V_k^T V_k)^{-1} V_k^T \phi = V_k^T \phi, \qquad P_{\text{prostate}} = V_k V_k^+ = V_k V_k^T.$$

### 2.2. Eigen-Leziuni & Regula de Decizie Tripartită (Turk & Pentland)
Pentru un set de antrenare $X \in \mathcal{M}_{M \times n}(\mathbb{R})$ ($M \ll n$), se aplică **trucul Sirovich–Kirby** via SVD pe matricea centrată $X_c = X - \mathbf{1}_M \mu^T = U\Sigma V^T$. Pentru o imagine test $x \in \mathbb{R}^n$:
- **Distanța față de subspațiu (eroarea de reconstrucție):** $d_{\text{sub}} = \|(I - P_{\text{prostate}})(x - \mu)\|_2 = \|x - \hat{x}\|_2$
- **Distanța de clasificare (Nearest Neighbor în $\mathbb{R}^k$):** $\varepsilon_{\min} = \min_{i=1,\dots,M} \|z - z_i\|_2$
- **Decizie:**
  1. $d_{\text{sub}} \ge \theta_{\text{sub}} \implies$ **Non-Prostată / Artefact** (respingere out-of-distribution)
  2. $d_{\text{sub}} < \theta_{\text{sub}}$ și $\varepsilon_{\min} \ge \theta_{\text{id}} \implies$ **Caz Necunoscut / Ambiguu (PIRADS 4)**
  3. $d_{\text{sub}} < \theta_{\text{sub}}$ și $\varepsilon_{\min} < \theta_{\text{id}} \implies$ **Clasă recunoscută** (`Benign BPH`, `Inflamație` sau `Malign PCa`)

### 2.3. Cele 4 Direcții de Separare RMN ($A = I + H + E$)
| Direcție | Formulă Matematică | Ce modelează în RMN multiparametric |
| :--- | :--- | :--- |
| **1. SVD** | $A = \sum_{k \in S_H} \sigma_k u_k v_k^T + \sum_{k \in S_I} \sigma_k u_k v_k^T$ | Separarea modurilor singulare dominante (structură globală) de modurile reziduale (inflamație / artefact). |
| **2. Robust PCA (IALM)** | $\min_{L,S} (\|L\|_* + \lambda \|S\|_1)$ s.t. $A = L + S$ | Componenta de rang redus $L$ captează anatomia benignă; componenta rară $S$ izolează leziunea focală / anomalia intensă. |
| **3. Tensor HOSVD** | $\mathcal{X} \in \mathbb{R}^{H \times W \times 4}$ (`T2, DWI, ADC, DCE`) | Exploatează corelația inter-secvență prin desfășurare după modul 3 (canale RMN). |
| **4. NMF** | $A \approx WH,\; W \ge 0,\; H \ge 0$ | Descompunere aditivă nenegativă (update-uri multiplicative Lee–Seung), fără anulări negative lipsite de sens fizic. |

---

## 3. Notă Metodologică Privind Datele

Deoarece nu a fost furnizat un set clinic real (bazele publice de RMN prostatic, precum ProstateX sau TCIA, necesită descărcare separată și preprocesare DICOM/NIfTI), proiectul utilizează **fantome RMN multiparametrice sintetice, deterministe și justificabile anatomic** ($32 \times 32 = 1024$ pixeli × 4 secvențe `T2`, `DWI`, `ADC`, `DCE`), cu *ground truth* cunoscut exact pentru:
- **BPH (Hiperplazie Benignă):** nodul lin în zona de tranziție (TZ), semnal T2 conservat, ADC ridicat;
- **Prostatită (Inflamație):** model difuz/cuneiform în zona periferică (PZ), restricție moderată DWI/ADC, priză precoce DCE;
- **Cancer de Prostată (Malign PIRADS 4):** leziune focală lenticulară în PZ, hiposemnal T2 marcat, hipersemnal DWI pronunțat, ADC puternic scăzut;
- **Suprapunere PIRADS 4 ($A = I + H + E$):** compoziție aditivă controlabilă cu parametri ($\alpha_I, \alpha_H, \sigma_E$).

În plus, interfața web include butonul **„Încarcă RMN”**, permițând testarea imediată a algoritmilor SVD, Robust PCA, NMF și clasificatorului Eigen-leziuni pe orice imagine grayscale reală (PNG/JPG).

> **Avertisment:** Acest repository reprezintă exclusiv un proiect academic/educațional de algebră liniară și nu constituie un instrument medical de diagnostic clinic.

---

## 4. Structura Repository-ului

```text
├── README.md                     # Documentație academică și ghid de utilizare
├── python/
│   ├── eigen_prostate.py         # Implementare independentă NumPy (SVD, RPCA, NMF, HOSVD)
│   └── requirements.txt          # Dependențe Python (numpy, matplotlib)
├── src/
│   ├── math/
│   │   ├── linalg.ts             # Jacobi eigen, Thin SVD (Sirovich–Kirby), Moore–Penrose, PSNR
│   │   ├── syntheticMri.ts       # Generator fantome mpMRI (T2, DWI, ADC, DCE) + A = I + H + E
│   │   ├── eigenProstate.ts      # Clasificator Turk & Pentland, EVR, denoising, matrice confuzie
│   │   ├── separations.ts        # Separare SVD, Robust PCA (IALM), Tensor HOSVD, NMF
│   │   └── linalg.test.ts        # Teste unitare automate (node:test)
│   ├── components/               # Vizualizări Canvas/SVG și console interactive
│   └── App.tsx                   # Interfața principală EigenProstate
└── package.json
```

---

## 5. Rulare Locală și Testare

### Aplicația Web Interactivă (Node.js)
```bash
npm install
npm run dev          # http://localhost:3000
npx tsx --test src/math/linalg.test.ts   # Teste matematice (Penrose, SVD, RPCA, NMF)
```

### Scriptul Python Independent
```bash
pip install -r python/requirements.txt
python3 python/eigen_prostate.py
```

Scriptul verifică numeric condițiile Moore–Penrose, exemplele didactice din Cursul 9, acuratețea clasificatorului Eigen-leziuni în funcție de $k$, convergența Robust PCA (IALM), NMF și HOSVD pe tensorul 4-canal `(T2, DWI, ADC, DCE)`.
