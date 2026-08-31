"""
Gera uma figura simples do pipeline do DCA para usar no relatorio.

Objetivo: ter um diagrama "limpo" e reproduzivel (sem depender de ferramentas externas).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def _draw_box(ax, x: float, y: float, w: float, h: float, text: str, fc: str) -> None:
    # Import aqui para evitar custo/side-effects quando este modulo e importado noutros sitios.
    from matplotlib.patches import FancyBboxPatch

    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.2,
        edgecolor="#333333",
        facecolor=fc,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=11,
        color="#111111",
        linespacing=1.2,
    )


def _draw_arrow(ax, x0: float, y0: float, x1: float, y1: float) -> None:
    from matplotlib.patches import FancyArrowPatch

    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="->",
            mutation_scale=26,
            linewidth=1.4,
            color="#333333",
        )
    )


def _draw_step_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str,
    *,
    title_fs: float = 12,
    body_fs: float = 10.6,
) -> None:
    """
    Caixa com titulo (a bold) e corpo (texto normal).

    Ajuda a manter legibilidade quando a figura e usada em 2 colunas.
    """

    from matplotlib.patches import FancyBboxPatch

    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.2,
        edgecolor="#333333",
        facecolor=fc,
    )
    ax.add_patch(box)

    ax.text(
        x + w / 2,
        y + h * 0.88,
        title,
        ha="center",
        va="top",
        fontsize=title_fs,
        weight="bold",
        color="#111111",
    )
    ax.text(
        x + w / 2,
        y + h * 0.62,
        body,
        ha="center",
        va="top",
        fontsize=body_fs,
        color="#111111",
        linespacing=1.18,
    )


def _draw_horizontal(ax) -> None:
    # Layout: 5 caixas horizontais (cabem bem numa pagina de 1 coluna).
    y = 0.22
    h = 0.56
    w = 0.17
    gap = 0.03
    x0 = 0.015
    xs = [x0 + i * (w + gap) for i in range(5)]

    _draw_box(
        ax,
        xs[0],
        y,
        w,
        h,
        "Dados (CSV)\nUNSW-NB15 / CIC-IDS2017\n+\nLimpeza e min-max\najustado na calibracao",
        fc="#F2F2F2",
    )
    _draw_box(
        ax,
        xs[1],
        y,
        w,
        h,
        "Extracao de sinais\natributos do fluxo ->\nPAMP / Danger / Safe\ncombinacao interna",
        fc="#FFF3CD",
    )
    _draw_box(
        ax,
        xs[2],
        y,
        w,
        h,
        "DCA (celulas)\npopulacao fixa; random_k\n5 celulas/fluxo\npesos globais em CSM/K\nmigracao por limiar\nmature / semi-mature",
        fc="#D7ECFF",
    )
    _draw_box(
        ax,
        xs[3],
        y,
        w,
        h,
        "Agregacao por antigeno\nchave definida na calibracao\napresentacoes mature /\nsemi-mature\nMCAV incremental",
        fc="#DFF5E1",
    )
    _draw_box(
        ax,
        xs[4],
        y,
        w,
        h,
        "Decisao\nminimo de apresentacoes\n+ limiar do MCAV\nInconclusivo / Normal / Ataque\nmetricas na avaliacao",
        fc="#F8D7DA",
    )

    # Setas entre caixas
    yc = y + h / 2
    for i in range(4):
        _draw_arrow(ax, xs[i] + w, yc, xs[i + 1], yc)


def _draw_vertical(ax) -> None:
    # Versao "2-colunas friendly": caixas na vertical para caber num \columnwidth mantendo legibilidade.
    x = 0.15
    w = 0.70
    h = 0.14
    gap = 0.045
    y_top = 0.78
    ys = [y_top - i * (h + gap) for i in range(5)]

    _draw_box(
        ax,
        x,
        ys[0],
        w,
        h,
        "Dados (CSV) + pre-processamento\nUNSW-NB15 / CIC-IDS2017\nlimpeza; min-max ajustado na calibracao",
        fc="#F2F2F2",
    )
    _draw_box(
        ax,
        x,
        ys[1],
        w,
        h,
        "Extracao de sinais (Teoria do Perigo)\natributos do fluxo -> PAMP / Danger / Safe\ncombinacao interna",
        fc="#FFF3CD",
    )
    _draw_box(
        ax,
        x,
        ys[2],
        w,
        h,
        "DCA (celulas dendriticas)\npopulacao fixa; random_k: 5 celulas/fluxo\npesos globais em CSM/K\nmigracao por limiar; mature / semi-mature",
        fc="#D7ECFF",
    )
    _draw_box(
        ax,
        x,
        ys[3],
        w,
        h,
        "Agregacao por antigeno\nchave definida na calibracao; apresentacoes celulares\nMCAV incremental por antigeno",
        fc="#DFF5E1",
    )
    _draw_box(
        ax,
        x,
        ys[4],
        w,
        h,
        "Decisao e avaliacao\nminimo de apresentacoes + limiar do MCAV\nInconclusivo / Normal / Ataque; metricas na avaliacao",
        fc="#F8D7DA",
    )

    # Setas entre caixas (para baixo)
    xc = x + w / 2
    for i in range(4):
        _draw_arrow(ax, xc, ys[i] - 0.01, xc, ys[i + 1] + h + 0.01)


def _draw_vertical_pretty(ax) -> None:
    """
    Variante vertical para 2 colunas (PT com acentos e menos texto por caixa).
    """

    x = 0.08
    w = 0.84
    h = 0.13
    gap = 0.06
    y_top = 0.79
    ys = [y_top - i * (h + gap) for i in range(5)]

    _draw_step_box(
        ax,
        x,
        ys[0],
        w,
        h,
        "1. Dados e pré-processamento",
        "CSV (UNSW-NB15 / CIC-IDS2017)\nlimpeza dos registos\nmin-max ajustado apenas na calibração",
        fc="#F2F2F2",
    )
    _draw_step_box(
        ax,
        x,
        ys[1],
        w,
        h,
        "2. Extração de sinais",
        "atributos do fluxo -> PAMP / Danger / Safe\n(Teoria do Perigo)\ncombinação interna dos componentes",
        fc="#FFF3CD",
    )
    _draw_step_box(
        ax,
        x,
        ys[2],
        w,
        h,
        "3. DCA (células dendríticas)",
        "população fixa; random_k: 5 células/fluxo\npesos globais em CSM e K\nmigração por limiar\nmature / semi-mature",
        fc="#D7ECFF",
        title_fs=11.7,
    )
    _draw_step_box(
        ax,
        x,
        ys[3],
        w,
        h,
        "4. Agregação por antigénio",
        "chave definida na calibração\napresentações mature / semi-mature\nMCAV incremental por antigénio",
        fc="#DFF5E1",
        title_fs=11.7,
    )
    _draw_step_box(
        ax,
        x,
        ys[4],
        w,
        h,
        "5. Decisão e avaliação",
        "mínimo de apresentações + limiar do MCAV\nInconclusivo / Normal / Ataque\nmétricas calculadas na avaliação",
        fc="#F8D7DA",
    )

    # Setas entre caixas (para baixo)
    xc = x + w / 2
    for i in range(4):
        _draw_arrow(ax, xc, ys[i] - 0.01, xc, ys[i + 1] + h + 0.01)


def _draw_vertical_pretty_no_arrows(ax) -> None:
    """
    Variante vertical (2 colunas) sem setas e com maior espacamento entre caixas.

    Esta versao e util quando se quer um diagrama ainda mais "limpo" num relatorio a 2 colunas.
    """

    x = 0.08
    w = 0.84
    h = 0.09
    gap = 0.12
    y_top = 0.84
    ys = [y_top - i * (h + gap) for i in range(5)]

    _draw_step_box(
        ax,
        x,
        ys[0],
        w,
        h,
        "1. Dados e pré-processamento",
        "CSV (UNSW-NB15 / CIC-IDS2017)\nlimpeza dos registos\nmin-max ajustado apenas na calibração",
        fc="#F2F2F2",
        title_fs=11.7,
        body_fs=10.2,
    )
    _draw_step_box(
        ax,
        x,
        ys[1],
        w,
        h,
        "2. Extração de sinais",
        "atributos do fluxo -> PAMP / Danger / Safe\n(Teoria do Perigo)\ncombinação interna dos componentes",
        fc="#FFF3CD",
        title_fs=11.7,
        body_fs=10.2,
    )
    _draw_step_box(
        ax,
        x,
        ys[2],
        w,
        h,
        "3. DCA (células dendríticas)",
        "população fixa; random_k: 5 células/fluxo\npesos globais em CSM e K\nmigração por limiar\nmature / semi-mature",
        fc="#D7ECFF",
        title_fs=11.4,
        body_fs=10.2,
    )
    _draw_step_box(
        ax,
        x,
        ys[3],
        w,
        h,
        "4. Agregação por antigénio",
        "chave definida na calibração\napresentações mature / semi-mature\nMCAV incremental por antigénio",
        fc="#DFF5E1",
        title_fs=11.4,
        body_fs=10.2,
    )
    _draw_step_box(
        ax,
        x,
        ys[4],
        w,
        h,
        "5. Decisão e avaliação",
        "mínimo de apresentações + limiar do MCAV\nInconclusivo / Normal / Ataque\nmétricas calculadas na avaliação",
        fc="#F8D7DA",
        title_fs=11.7,
        body_fs=10.2,
    )


def make_pipeline_figure(output_path: Path, layout: str = "horizontal") -> Path:
    # Em alguns ambientes (ex.: sandbox), o diretório default de config/cache do Matplotlib pode
    # não ser writable. Forçar um diretório dentro do repo evita warnings e timeouts.
    repo_root = Path(__file__).resolve().parents[1]
    mpl_dir = repo_root / "outputs" / ".mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))

    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if layout == "vertical":
        fig, ax = plt.subplots(figsize=(6.2, 9.0), dpi=250)
    elif layout == "vertical_pretty":
        fig, ax = plt.subplots(figsize=(4.4, 7.4), dpi=320)
    elif layout == "vertical_pretty_no_arrows":
        fig, ax = plt.subplots(figsize=(4.4, 7.8), dpi=320)
    else:
        fig, ax = plt.subplots(figsize=(13, 3.2), dpi=200)

    ax.set_xlim(0, 1)
    if layout == "vertical_pretty_no_arrows":
        # Dar algum espaco extra em cima para o titulo (sem comprimir as caixas).
        ax.set_ylim(0, 1.1)
    else:
        ax.set_ylim(0, 1)
    ax.axis("off")

    if layout == "vertical":
        _draw_vertical(ax)
    elif layout == "vertical_pretty":
        _draw_vertical_pretty(ax)
    elif layout == "vertical_pretty_no_arrows":
        _draw_vertical_pretty_no_arrows(ax)
    else:
        _draw_horizontal(ax)

    title_y = 0.96
    title_fs = 13
    if layout == "vertical_pretty_no_arrows":
        title_y = 1.07
        title_fs = 16

    ax.text(
        0.5,
        title_y,
        "Pipeline do DCA",
        ha="center",
        va="center",
        fontsize=title_fs,
        weight="bold",
        color="#111111",
    )

    fig.tight_layout(pad=0.6)
    pad_inches = 0.12 if layout != "vertical_pretty_no_arrows" else 0.22
    fig.savefig(output_path, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Gera a figura do pipeline do DCA (PNG).")
    parser.add_argument(
        "--output",
        default="figuras/pipeline_dca.png",
        help="Caminho de saida (default: figuras/pipeline_dca.png)",
    )
    parser.add_argument(
        "--layout",
        choices=("horizontal", "vertical", "vertical_pretty", "vertical_pretty_no_arrows"),
        default="horizontal",
        help=(
            "Layout do diagrama "
            "("
            "horizontal=1 coluna; "
            "vertical=legado; "
            "vertical_pretty=PT com acentos e melhor para 2 colunas; "
            "vertical_pretty_no_arrows=igual mas sem setas e com mais espacamento"
            ")."
        ),
    )
    args = parser.parse_args()

    out = make_pipeline_figure(Path(args.output), layout=args.layout)
    print(f"[OK] Figura gerada: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
