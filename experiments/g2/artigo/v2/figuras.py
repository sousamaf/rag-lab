"""Gera as figuras do artigo do G2 a partir das duas rodadas do experimento."""
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

G2 = Path(__file__).resolve().parents[2]
RODADAS = {
    "Rodada 1": G2 / "resultados" / "resultado.json",
    "Rodada 2": G2 / "results" / "20261204T083726Z-07ba1235" / "resultado.json",
}
COR_B0 = "#9AA5B1"
COR_R = {"Rodada 1": "#8DB8DE", "Rodada 2": "#1F5F99"}
COR_TXT = "#33363B"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.2, "axes.edgecolor": "#B8BEC6",
    "axes.labelcolor": COR_TXT, "xtick.color": COR_TXT, "ytick.color": COR_TXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
})

dados = {n: json.load(open(p, encoding="utf-8")) for n, p in RODADAS.items()}
ORDEM = [f"L0{i}" for i in range(1, 7)] + [f"S0{i}" for i in range(1, 7)] + [f"C0{i}" for i in range(1, 7)]


def media(run, variante, qid, metrica):
    return statistics.mean(r[metrica] for r in run["records"]
                           if r["variant"] == variante and r["id"] == qid)


# ---------------------------------------------------------------- Figura 1
fig, ax = plt.subplots(figsize=(7.05, 2.05))
largura = 0.38
for j, (nome, run) in enumerate(dados.items()):
    xs, ys = [], []
    for i, q in enumerate(ORDEM):
        xs.append(i + (j - 0.5) * largura)
        ys.append(media(run, "H1", q, "ndcg@5") - media(run, "B0", q, "ndcg@5"))
    ax.bar(xs, ys, largura, color=COR_R[nome], label=nome, zorder=3)
    for x, y, q in zip(xs, ys, ORDEM):
        dr = media(run, "H1", q, "recall@5") - media(run, "B0", q, "recall@5")
        if abs(dr) > 1e-9:
            ax.text(x, y + 0.025, "▲", ha="center", va="bottom", fontsize=5.6, color=COR_R[nome])
ax.axhline(0, color="#6B7380", lw=0.7, zorder=4)
for sep in (5.5, 11.5):
    ax.axvline(sep, color="#D5DAE0", lw=0.7, ls=(0, (3, 2)))
for centro, rotulo in ((2.5, "literais"), (8.5, "semânticas"), (14.5, "compostas")):
    ax.text(centro, 0.74, rotulo, ha="center", va="top", fontsize=7.2, color="#6B7380", style="italic")
for q, txt in (("S01", "instável"), ("S06", "instável")):
    i = ORDEM.index(q)
    ax.annotate(txt, xy=(i, -0.415), ha="center", va="top", fontsize=6.4, color="#B54708")
ax.set_xticks(range(len(ORDEM)))
ax.set_xticklabels(ORDEM)
ax.set_xlim(-0.6, len(ORDEM) - 0.4)
ax.set_ylim(-0.50, 0.76)
ax.set_ylabel("Δ nDCG@5 graduado\n(H1 − B0)")
ax.yaxis.grid(True, color="#EEF0F3", lw=0.6, zorder=0)
from matplotlib.lines import Line2D
alcas, rotulos = ax.get_legend_handles_labels()
alcas.append(Line2D([], [], ls="none", marker="^", ms=4, color="#6B7380"))
rotulos.append("recall@5 também muda")
ax.legend(alcas, rotulos, frameon=False, loc="upper left", ncol=1, handlelength=1.0,
          bbox_to_anchor=(0.005, 0.90), labelspacing=0.25)
fig.tight_layout(pad=0.3)
fig.savefig("fig1_delta_por_pergunta.pdf")

# ---------------------------------------------------------------- Figura 2
perfis = [("literal", "Literais"), ("semantica", "Semânticas"), ("composta", "Compostas")]
fig, ax = plt.subplots(figsize=(3.35, 1.75))
w = 0.26
series = [("B0 (as duas rodadas)", COR_B0, dados["Rodada 2"]["summary"]["B0"])]
for nome in dados:
    series.append((f"H1 · {nome.lower()}", COR_R[nome], dados[nome]["summary"]["H1"]))
for k, (rot, cor, resumo) in enumerate(series):
    vals = [resumo["por_perfil"][p]["ndcg@5"] for p, _ in perfis]
    xs = [i + (k - 1) * w for i in range(len(perfis))]
    ax.bar(xs, vals, w, color=cor, label=rot, zorder=3)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.012, f"{v:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=5.8, color=COR_TXT)
ax.set_xticks(range(len(perfis)))
ax.set_xticklabels([r for _, r in perfis])
ax.set_ylim(0.6, 1.04)
ax.set_ylabel("nDCG@5 graduado")
ax.yaxis.grid(True, color="#EEF0F3", lw=0.6, zorder=0)
ax.legend(frameon=False, fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, 1.30), ncol=3,
          handlelength=0.9, columnspacing=0.8)
fig.tight_layout(pad=0.3)
fig.savefig("fig2_perfil.pdf")
print("ok")
