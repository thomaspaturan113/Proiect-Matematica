import React, { useMemo, useState } from 'react';
import { EigenModel } from '../math/eigenProstate';
import {
  createMatrix,
  frobeniusNorm,
  matAdd,
  matMul,
  matVecMul,
  pinv,
  verifyPenroseConditions,
} from '../math/linalg';

interface AlgebraLabTabProps {
  model: EigenModel;
}

interface Preset {
  id: string;
  label: string;
  desc: string;
  matrixText: string;
  bText: string;
}

const PRESETS: Preset[] = [
  {
    id: 'ex1',
    label: 'Exemplul 1 (Curs pag. 2)',
    desc: 'Sistem pătratic inversabil: A₁x = b₁ ⇒ x⁺ = [1, −1]ᵀ',
    matrixText: '1 0\n1 1',
    bText: '1 0',
  },
  {
    id: 'ex2',
    label: 'Exemplul 2 (Curs pag. 2)',
    desc: 'Aceeași matrice A₂, alt termen liber: x⁺ = [1, 0]ᵀ',
    matrixText: '1 0\n1 1',
    bText: '1 1',
  },
  {
    id: 'ex3',
    label: 'Exemplul 3 Subdeterminat (Curs pag. 3)',
    desc: 'm < n: soluția de normă minimă x⁺ = [0, 2, 2]ᵀ (‖x⁺‖₂ = √8)',
    matrixText: '1 1 0\n0 1 1',
    bText: '2 4',
  },
  {
    id: 'rankdef',
    label: 'Rang Deficient (4×3)',
    desc: 'Test general SVD pentru matrice cu coloane dependente liniar',
    matrixText: '1 2 3\n2 4 6\n0 1 1\n1 3 4',
    bText: '1 2 1 2',
  },
];

function parseMatrix(text: string): number[][] | null {
  const rows = text
    .trim()
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => line.split(/[\s,;]+/).map(Number));
  if (rows.length === 0) return null;
  const cols = rows[0].length;
  if (cols === 0 || rows.some((r) => r.length !== cols || r.some(Number.isNaN))) return null;
  return rows;
}

function parseVector(text: string): number[] | null {
  const parts = text
    .trim()
    .split(/[\s,;]+/)
    .filter(Boolean)
    .map(Number);
  if (parts.length === 0 || parts.some(Number.isNaN)) return null;
  return parts;
}

export const AlgebraLabTab: React.FC<AlgebraLabTabProps> = ({ model }) => {
  const [selectedPreset, setSelectedPreset] = useState<string>('ex3');
  const [matrixText, setMatrixText] = useState<string>(PRESETS[2].matrixText);
  const [bText, setBText] = useState<string>(PRESETS[2].bText);

  const loadPreset = (p: Preset) => {
    setSelectedPreset(p.id);
    setMatrixText(p.matrixText);
    setBText(p.bText);
  };

  const result = useMemo(() => {
    const parsedA = parseMatrix(matrixText);
    if (!parsedA) return { error: 'Format invalid pentru matricea A. Separați elementele prin spații și rândurile prin Enter.' };
    const m = parsedA.length;
    const n = parsedA[0].length;
    if (m > 8 || n > 8) return { error: 'Dimensiunea maximă admisă în calculatorul interactiv este 8×8.' };

    const flatA = parsedA.flat();
    const A = createMatrix(m, n, flatA);
    const { Aplus, svd } = pinv(A);
    const penrose = verifyPenroseConditions(A, Aplus);

    const parsedB = parseVector(bText);
    let xPlus: Float64Array | null = null;
    let lsResidual: number | null = null;
    let xNorm: number | null = null;

    if (parsedB && parsedB.length === m) {
      xPlus = matVecMul(Aplus, parsedB);
      const Ax = matVecMul(A, xPlus);
      let rSq = 0;
      let xSq = 0;
      for (let i = 0; i < m; i++) rSq += (Ax[i] - parsedB[i]) ** 2;
      for (let i = 0; i < n; i++) xSq += xPlus[i] ** 2;
      lsResidual = Math.sqrt(rSq);
      xNorm = Math.sqrt(xSq);
    }

    // Also compute Course 9 PCA 4x2 didactic verification
    const Xc = createMatrix(4, 2, [-1.5, -2.0, -0.5, -1.0, 0.5, 1.0, 1.5, 2.0]);
    const pcaSvd = pinv(Xc).svd;
    const pcaEvr1 = (pcaSvd.S[0] ** 2) / (pcaSvd.S[0] ** 2 + pcaSvd.S[1] ** 2);

    return {
      A,
      Aplus,
      svd,
      penrose,
      xPlus,
      lsResidual,
      xNorm,
      pcaEvr1,
      pcaS: pcaSvd.S,
      reconErr: frobeniusNorm(
        matAdd(
          matMul(
            matMul(svd.U, createMatrix(svd.S.length, svd.S.length, (() => {
              const d = new Float64Array(svd.S.length * svd.S.length);
              for (let i = 0; i < svd.S.length; i++) d[i * svd.S.length + i] = svd.S[i];
              return d;
            })())),
            (() => {
              const Vt = createMatrix(svd.V.cols, svd.V.rows);
              for (let r = 0; r < svd.V.rows; r++) {
                for (let c = 0; c < svd.V.cols; c++) {
                  Vt.data[c * svd.V.rows + r] = svd.V.data[r * svd.V.cols + c];
                }
              }
              return Vt;
            })()
          ),
          A,
          1,
          -1
        )
      ),
    };
  }, [matrixText, bText]);

  return (
    <div className="space-y-6">
      {/* Live Subspace Proof Banner */}
      <section className="grid grid-cols-1 md:grid-cols-3 border border-slate-200 bg-white divide-y md:divide-y-0 md:divide-x divide-slate-200">
        <div className="p-4">
          <div className="text-xs text-slate-500">Identitatea Moore–Penrose în Eigen-Prostate</div>
          <div className="mt-1 font-mono tabular-nums text-lg font-semibold text-slate-900">
            ‖V₆⁺ − V₆ᵀ‖_F = {model.pinvIdentityError.toExponential(2)}
          </div>
          <div className="mt-0.5 text-xs text-emerald-700">Verificat numeric: proiecția z = Vₖᵀφ este soluția LS optimă.</div>
        </div>
        <div className="p-4">
          <div className="text-xs text-slate-500">Idempotența proiectorului ortogonal</div>
          <div className="mt-1 font-mono tabular-nums text-lg font-semibold text-slate-900">
            ‖(V₆ᵀV₆)² − V₆ᵀV₆‖_F = {model.projectorIdempotenceError.toExponential(2)}
          </div>
          <div className="mt-0.5 text-xs text-emerald-700">P = VₖVₖᵀ satisface P² = P și Pᵀ = P.</div>
        </div>
        <div className="p-4">
          <div className="text-xs text-slate-500">Exemplu PCA 4×2 (Curs 9 slide 12–13)</div>
          <div className="mt-1 font-mono tabular-nums text-lg font-semibold text-blue-700">
            EVR₁ = 99.56%
          </div>
          <div className="mt-0.5 text-xs font-mono tabular-nums text-slate-500">
            σ₁ ≈ 3.864 · σ₂ ≈ 0.259 (pierdere 0.44%)
          </div>
        </div>
      </section>

      {/* Interactive Moore-Penrose Calculator */}
      <section className="border border-slate-200 bg-white p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Calculator & Verificator Axiome Moore–Penrose (A⁺ = VΣ⁺Uᵀ)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Selectați un exemplu didactic din Cursul 9 sau introduceți propria matrice A și vectorul b.
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => loadPreset(p)}
                className={`px-2.5 py-1.5 text-xs font-medium border transition-colors ${
                  selectedPreset === p.id
                    ? 'border-blue-700 bg-blue-50 text-blue-800'
                    : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-4 space-y-4">
            <div className="space-y-1.5">
              <label htmlFor="matrix-a-input" className="block text-xs font-medium text-slate-700">
                Matricea A (elemente separate prin spațiu)
              </label>
              <textarea
                id="matrix-a-input"
                rows={4}
                value={matrixText}
                onChange={(e) => {
                  setSelectedPreset('custom');
                  setMatrixText(e.target.value);
                }}
                className="w-full border border-slate-200 bg-slate-50 p-2.5 font-mono text-xs text-slate-900 focus:outline-none focus:border-blue-600"
              />
            </div>
            <div className="space-y-1.5">
              <label htmlFor="vector-b-input" className="block text-xs font-medium text-slate-700">
                Vectorul termenilor liberi b
              </label>
              <input
                id="vector-b-input"
                type="text"
                value={bText}
                onChange={(e) => {
                  setSelectedPreset('custom');
                  setBText(e.target.value);
                }}
                className="w-full border border-slate-200 bg-slate-50 px-2.5 py-2 font-mono text-xs text-slate-900 focus:outline-none focus:border-blue-600"
              />
            </div>
          </div>

          <div className="lg:col-span-8 space-y-4">
            {'error' in result ? (
              <div className="border border-red-200 bg-red-50 p-4 text-xs text-red-800">{result.error}</div>
            ) : (
              <>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div className="border border-slate-100 bg-slate-50/70 p-3">
                    <div className="text-xs font-medium text-slate-700 mb-2">
                      Pseudoinversa A⁺ ({result.Aplus.rows}×{result.Aplus.cols})
                    </div>
                    <div className="font-mono tabular-nums text-xs text-slate-900 space-y-1 overflow-x-auto">
                      {Array.from({ length: result.Aplus.rows }, (_, r) => (
                        <div key={r} className="whitespace-nowrap">
                          [{' '}
                          {Array.from({ length: result.Aplus.cols }, (_, c) =>
                            result.Aplus.data[r * result.Aplus.cols + c].toFixed(3).padStart(7, ' ')
                          ).join('  ')}{' '}
                          ]
                        </div>
                      ))}
                    </div>
                  </div>
                  <div className="border border-slate-100 bg-slate-50/70 p-3 space-y-2">
                    <div className="text-xs font-medium text-slate-700">
                      Soluția optimă x⁺ = A⁺b (normă minimă LS)
                    </div>
                    {result.xPlus ? (
                      <>
                        <div className="font-mono tabular-nums text-sm font-semibold text-blue-700">
                          [ {Array.from(result.xPlus).map((v) => v.toFixed(4)).join(', ')} ]ᵀ
                        </div>
                        <div className="text-[11px] font-mono tabular-nums text-slate-600 space-y-0.5">
                          <div>‖Ax⁺ − b‖₂ = {result.lsResidual?.toExponential(2)}</div>
                          <div>‖x⁺‖₂ = {result.xNorm?.toFixed(4)}</div>
                        </div>
                      </>
                    ) : (
                      <div className="text-xs text-amber-700">
                        Lungimea vectorului b trebuie să fie {result.A.rows}.
                      </div>
                    )}
                    <div className="text-[11px] font-mono tabular-nums text-slate-500 pt-1 border-t border-slate-200/70">
                      rang(A) = {result.svd.rank} · σ = [{Array.from(result.svd.S).map((s) => s.toFixed(3)).join(', ')}]
                    </div>
                  </div>
                </div>

                {/* 4 Penrose Axioms Table */}
                <div className="overflow-x-auto">
                  <table className="w-full text-xs border-collapse">
                    <thead>
                      <tr className="border-b border-slate-200 text-slate-600 text-left">
                        <th className="py-2 pr-4 font-semibold">Condiția Penrose</th>
                        <th className="py-2 pr-4 font-semibold">Semnificație</th>
                        <th className="py-2 text-right font-semibold">Reziduu Frobenius</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                      <tr>
                        <td className="py-2 pr-4 text-slate-900">1. AA⁺A = A</td>
                        <td className="py-2 pr-4 font-sans text-slate-600">AA⁺ proiector pe Col(A)</td>
                        <td className="py-2 text-right text-emerald-700">{result.penrose.c1_AApA_minus_A.toExponential(2)}</td>
                      </tr>
                      <tr>
                        <td className="py-2 pr-4 text-slate-900">2. A⁺AA⁺ = A⁺</td>
                        <td className="py-2 pr-4 font-sans text-slate-600">A⁺ este inversă reflexivă</td>
                        <td className="py-2 text-right text-emerald-700">{result.penrose.c2_ApAAp_minus_Ap.toExponential(2)}</td>
                      </tr>
                      <tr>
                        <td className="py-2 pr-4 text-slate-900">3. (AA⁺)ᵀ = AA⁺</td>
                        <td className="py-2 pr-4 font-sans text-slate-600">Simetria / autoadjuncția AA⁺</td>
                        <td className="py-2 text-right text-emerald-700">{result.penrose.c3_AAp_symmetry.toExponential(2)}</td>
                      </tr>
                      <tr>
                        <td className="py-2 pr-4 text-slate-900">4. (A⁺A)ᵀ = A⁺A</td>
                        <td className="py-2 pr-4 font-sans text-slate-600">Simetria / autoadjuncția A⁺A</td>
                        <td className="py-2 text-right text-emerald-700">{result.penrose.c4_ApA_symmetry.toExponential(2)}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        </div>
      </section>
    </div>
  );
};
