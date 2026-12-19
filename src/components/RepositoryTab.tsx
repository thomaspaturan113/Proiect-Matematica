import React, { useState } from 'react';
import { Check, Copy, FileCode2, FileText, FolderGit2, Terminal } from 'lucide-react';

const REPO_FILES = [
  { path: 'README.md', desc: 'Documentație academică completă în limba română (ecuații, metodologie, referințe Curs 9 & Turk–Pentland)' },
  { path: 'python/eigen_prostate.py', desc: 'Implementare independentă Python / NumPy (SVD, Moore–Penrose, RPCA IALM, NMF, HOSVD, matplotlib)' },
  { path: 'python/requirements.txt', desc: 'Dependențe Python (numpy, matplotlib)' },
  { path: 'src/math/linalg.ts', desc: 'Motor algebră liniară (Jacobi eigen, Thin SVD Sirovich–Kirby, pseudoinversa Moore–Penrose, PSNR)' },
  { path: 'src/math/syntheticMri.ts', desc: 'Generator determinist mpMRI (T2, DWI, ADC, DCE) conform modelului aditiv A = I + H + E' },
  { path: 'src/math/eigenProstate.ts', desc: 'Clasificator Eigen-leziuni, EVR, proiecție ortogonală și regulă tripartită Turk & Pentland' },
  { path: 'src/math/separations.ts', desc: 'Separare SVD, Robust PCA (IALM), Tensor HOSVD (Mod-3) și NMF (Lee–Seung)' },
  { path: 'src/math/linalg.test.ts', desc: '5 teste unitare automate (exemplele Curs 9, axiomele Penrose, convergența RPCA/NMF)' },
];

const PYTHON_CMD = `pip install -r python/requirements.txt
python3 python/eigen_prostate.py`;

const NODE_CMD = `npm install
npx tsx --test src/math/linalg.test.ts
npm run dev`;

export const RepositoryTab: React.FC = () => {
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const copyText = (key: string, value: string) => {
    navigator.clipboard?.writeText(value).catch(() => {});
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1800);
  };

  return (
    <div className="space-y-6">
      <section className="border border-slate-200 bg-white p-6 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1 max-w-2xl">
            <h2 className="text-base font-semibold text-slate-900">
              Pachetul GitHub pregătit pentru predarea proiectului
            </h2>
            <p className="text-sm text-slate-600">
              Toate fișierele necesare (aplicația interactivă TypeScript, scriptul independent Python/NumPy, testele matematice și README-ul academic în română) sunt deja incluse în acest proiect. Folosiți butonul <strong>GitHub</strong> din conversație pentru a crea sau sincroniza repository-ul pe contul dvs., apoi includeți linkul în PDF-ul cu teoria.
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs font-mono text-slate-600 border border-slate-200 bg-slate-50 px-3 py-2">
            <FolderGit2 className="w-4 h-4 text-blue-700" />
            <span>eigenprostate-mpmri</span>
          </div>
        </div>

        {/* File table */}
        <div className="border border-slate-200 overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="py-2.5 px-4 font-semibold">Fișier în repository</th>
                <th className="py-2.5 px-4 font-semibold">Rol / Conținut</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {REPO_FILES.map((f) => (
                <tr key={f.path}>
                  <td className="py-2.5 px-4 font-mono text-slate-900 whitespace-nowrap">
                    <div className="flex items-center gap-2">
                      {f.path.endsWith('.md') ? (
                        <FileText className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                      ) : (
                        <FileCode2 className="w-3.5 h-3.5 text-blue-600 shrink-0" />
                      )}
                      <span>{f.path}</span>
                    </div>
                  </td>
                  <td className="py-2.5 px-4 text-slate-600">{f.desc}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="border border-slate-200 bg-white p-5 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
              <Terminal className="w-4 h-4 text-slate-500" />
              <span>Rulare locală — Python (NumPy)</span>
            </div>
            <button
              type="button"
              onClick={() => copyText('py', PYTHON_CMD)}
              className="flex items-center gap-1.5 text-xs text-slate-600 hover:text-blue-700 border border-slate-200 px-2.5 py-1"
            >
              {copiedKey === 'py' ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
              <span>{copiedKey === 'py' ? 'Copiat' : 'Copiază'}</span>
            </button>
          </div>
          <pre className="border border-slate-200 bg-slate-950 text-slate-100 p-3.5 text-xs font-mono overflow-x-auto leading-relaxed">
            {PYTHON_CMD}
          </pre>
          <p className="text-xs text-slate-500">
            Generează verificările Moore–Penrose, EVR, clasificarea pe 9 cazuri test, convergența Robust PCA/NMF și figura comparativă <code className="font-mono">python/outputs/separare_pirads4.png</code>.
          </p>
        </section>

        <section className="border border-slate-200 bg-white p-5 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
              <Terminal className="w-4 h-4 text-slate-500" />
              <span>Rulare locală — Aplicația Web & Teste</span>
            </div>
            <button
              type="button"
              onClick={() => copyText('node', NODE_CMD)}
              className="flex items-center gap-1.5 text-xs text-slate-600 hover:text-blue-700 border border-slate-200 px-2.5 py-1"
            >
              {copiedKey === 'node' ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
              <span>{copiedKey === 'node' ? 'Copiat' : 'Copiază'}</span>
            </button>
          </div>
          <pre className="border border-slate-200 bg-slate-950 text-slate-100 p-3.5 text-xs font-mono overflow-x-auto leading-relaxed">
            {NODE_CMD}
          </pre>
          <p className="text-xs text-slate-500">
            Testele unitare verifică numeric condițiile Penrose (&lt;10⁻⁸), exemplele didactice din Cursul 9, identitatea Vₖ⁺ = Vₖᵀ, Robust PCA (IALM) și NMF.
          </p>
        </section>
      </div>
    </div>
  );
};
