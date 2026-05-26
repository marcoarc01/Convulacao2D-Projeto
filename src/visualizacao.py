# Gera os graficos do projeto (Matplotlib) e salva cada um em PNG.

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .implementacoes import convolucao_cpu_paralela
except ImportError:
    from implementacoes import convolucao_cpu_paralela


# Onde os PNGs vao ser salvos.
_PASTA_RESULTADOS = os.path.join(os.path.dirname(__file__), "..", "resultados")

# Cor fixa pra cada implementacao, igual em todos os graficos.
CORES: dict[str, str] = {
    "sequencial": "#d62728",   # vermelho
    "cpu_paralela": "#ff7f0e",  # laranja
    "gpu": "#2ca02c",          # verde
}

# Nomes bonitos pra usar nas legendas.
ROTULOS: dict[str, str] = {
    "sequencial": "Sequencial",
    "cpu_paralela": "CPU Paralela (Numba)",
    "gpu": "GPU (CuPy)",
}

# Fonte maior pra ficar legivel no projetor.
plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 11,
        "figure.dpi": 110,
    }
)


def _salvar_e_exibir(fig: plt.Figure, nome_arquivo: str) -> None:
    # Salva o grafico em PNG e mostra ele na tela.
    os.makedirs(_PASTA_RESULTADOS, exist_ok=True)
    caminho = os.path.join(_PASTA_RESULTADOS, nome_arquivo)
    fig.savefig(caminho, dpi=120, bbox_inches="tight")
    plt.show()
    print(f"Gráfico salvo em: {caminho}")


def plotar_filtros(imagem: np.ndarray, kernels_dict: dict) -> None:
    # Mostra a imagem original e o efeito de cada filtro lado a lado.
    imagem = np.ascontiguousarray(imagem, dtype=np.float32)

    # Filtros que vao aparecer (chave no dicionario, titulo no grafico).
    filtros = [
        ("box_blur", "Box Blur"),
        ("gaussiano_5x5", "Gaussiano"),
        ("sobel_x", "Sobel X"),
        ("laplaciano", "Laplaciano"),
        ("sharpen", "Sharpen"),
    ]

    fig, eixos = plt.subplots(2, 3, figsize=(13, 8))
    eixos = eixos.ravel()

    # Primeiro quadro: a imagem sem filtro.
    eixos[0].imshow(imagem, cmap="gray")
    eixos[0].set_title("Original")
    eixos[0].axis("off")

    # Demais quadros: a imagem depois de cada filtro.
    for posicao, (chave, titulo) in enumerate(filtros, start=1):
        resultado = convolucao_cpu_paralela(imagem, kernels_dict[chave])
        eixos[posicao].imshow(resultado, cmap="gray")
        eixos[posicao].set_title(titulo)
        eixos[posicao].axis("off")

    fig.suptitle("Efeito dos filtros de convolução 2D", fontsize=16)
    fig.tight_layout()
    _salvar_e_exibir(fig, "filtros.png")


def plotar_tempos(df: pd.DataFrame) -> None:
    # Barras do tempo de execucao por tamanho de imagem (eixo Y em log).
    resumo = (
        df.groupby(["tamanho_imagem", "implementacao"])["tempo_ms"]
        .median()
        .reset_index()
    )

    tamanhos = sorted(resumo["tamanho_imagem"].unique())
    presentes = resumo["implementacao"].unique()
    implementacoes = [i for i in ("sequencial", "cpu_paralela", "gpu") if i in presentes]

    posicoes = np.arange(len(tamanhos))
    largura_barra = 0.8 / max(len(implementacoes), 1)

    fig, eixo = plt.subplots(figsize=(11, 6))
    # Uma barra por implementacao dentro de cada grupo de tamanho.
    for indice, impl in enumerate(implementacoes):
        sub = resumo[resumo["implementacao"] == impl].set_index("tamanho_imagem")
        alturas = [sub["tempo_ms"].get(tam, np.nan) for tam in tamanhos]
        deslocamento = (indice - (len(implementacoes) - 1) / 2) * largura_barra
        eixo.bar(
            posicoes + deslocamento,
            alturas,
            largura_barra,
            label=ROTULOS[impl],
            color=CORES[impl],
        )

    # Escala log porque os tempos sao muito diferentes entre si.
    eixo.set_yscale("log")
    eixo.set_xlabel("Tamanho da imagem (lado em pixels)")
    eixo.set_ylabel("Tempo de execução (ms) — escala log")
    eixo.set_title("Tempo de execução por implementação")
    eixo.set_xticks(posicoes)
    eixo.set_xticklabels([f"{tam}×{tam}" for tam in tamanhos])
    eixo.legend()
    eixo.grid(axis="y", which="both", linestyle="--", alpha=0.4)

    fig.tight_layout()
    _salvar_e_exibir(fig, "tempos.png")


def plotar_speedup(df: pd.DataFrame) -> None:
    # Mostra quantas vezes CPU e GPU sao mais rapidas que a sequencial.
    resumo = (
        df.groupby(["tamanho_imagem", "implementacao"])["speedup_vs_seq"]
        .median()
        .reset_index()
    )

    fig, eixo = plt.subplots(figsize=(11, 6))

    # Uma linha pra CPU e outra pra GPU.
    for impl in ("cpu_paralela", "gpu"):
        sub = (
            resumo[resumo["implementacao"] == impl]
            .dropna(subset=["speedup_vs_seq"])
            .sort_values("tamanho_imagem")
        )
        if not sub.empty:
            eixo.plot(
                sub["tamanho_imagem"],
                sub["speedup_vs_seq"],
                marker="o",
                linewidth=2,
                markersize=8,
                label=ROTULOS[impl],
                color=CORES[impl],
            )

    # Linha do 1x: abaixo dela nao houve ganho nenhum.
    eixo.axhline(1.0, color="gray", linestyle="--", linewidth=1.5, label="Baseline (1×)")
    eixo.set_xlabel("Tamanho da imagem (lado em pixels)")
    eixo.set_ylabel("Speedup (vezes mais rápido que o sequencial)")
    eixo.set_title("Speedup vs. implementação sequencial")
    eixo.legend()
    eixo.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    _salvar_e_exibir(fig, "speedup.png")


def plotar_overhead_gpu(detalhes_gpu: dict) -> None:
    # Barra empilhada mostrando quanto do tempo da GPU foi conta vs. copia de dados.
    etapas = [
        ("CPU → GPU (H2D)", detalhes_gpu["tempo_transferencia_h2d_ms"], "#1f77b4"),
        ("Computação na GPU", detalhes_gpu["tempo_computacao_ms"], "#2ca02c"),
        ("GPU → CPU (D2H)", detalhes_gpu["tempo_transferencia_d2h_ms"], "#9467bd"),
    ]

    fig, eixo = plt.subplots(figsize=(7, 7))

    # Empilha uma etapa em cima da outra.
    base = 0.0
    for rotulo, valor, cor in etapas:
        eixo.bar(
            ["Execução na GPU"],
            [valor],
            bottom=base,
            color=cor,
            label=f"{rotulo}: {valor:.3f} ms",
        )
        base += valor

    eixo.set_ylabel("Tempo (ms)")
    eixo.set_title(
        f"Composição do tempo na GPU (total: {detalhes_gpu['tempo_total_ms']:.3f} ms)"
    )
    eixo.legend()
    eixo.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    _salvar_e_exibir(fig, "overhead_gpu.png")
