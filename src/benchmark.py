# Mede e compara o desempenho das tres implementacoes e salva tudo em CSV.

from __future__ import annotations

import os
import time
from datetime import datetime

import numpy as np
import pandas as pd

# Funciona tanto importando o pacote src quanto rodando direto de dentro dele.
try:
    from .implementacoes import (
        convolucao_cpu_paralela,
        convolucao_gpu,
        convolucao_sequencial,
        gpu_disponivel,
    )
    from .kernels import gerar_gaussiano
except ImportError:
    from implementacoes import (
        convolucao_cpu_paralela,
        convolucao_gpu,
        convolucao_sequencial,
        gpu_disponivel,
    )
    from kernels import gerar_gaussiano


# Onde os CSVs vao ser salvos (sempre na raiz do projeto).
_PASTA_RESULTADOS = os.path.join(os.path.dirname(__file__), "..", "resultados")


def _medir_tempo_ms(
    funcao,
    img: np.ndarray,
    kernel: np.ndarray,
    n_repeticoes: int,
) -> float:
    # Roda a funcao varias vezes e devolve o tempo mediano em ms.
    # Primeira chamada descartada (warm-up): tira o custo de compilar/iniciar.
    funcao(img, kernel)

    tempos: list[float] = []
    for _ in range(n_repeticoes):
        inicio = time.perf_counter()
        funcao(img, kernel)
        fim = time.perf_counter()
        tempos.append((fim - inicio) * 1000.0)

    return float(np.median(tempos))


def rodar_benchmark(
    tamanhos_imagem: list[int],
    tamanhos_kernel: list[int],
    n_repeticoes: int = 3,
    pular_seq_acima_de: int = 512,
) -> pd.DataFrame:
    # Testa cada combinacao de tamanho de imagem x kernel x implementacao.
    tem_gpu = gpu_disponivel()
    if not tem_gpu:
        print(
            "Aviso: GPU não detectada. As medições de GPU serão ignoradas. "
            "Para incluí-las, ative o runtime de GPU (T4) no Colab."
        )

    # Semente fixa pra gerar sempre as mesmas imagens.
    gerador = np.random.default_rng(42)
    linhas: list[dict] = []

    for tamanho_imagem in tamanhos_imagem:
        # Imagem aleatoria float32 entre 0 e 1.
        img = gerador.random((tamanho_imagem, tamanho_imagem), dtype=np.float32)
        megapixels = (tamanho_imagem * tamanho_imagem) / 1e6

        for tamanho_kernel in tamanhos_kernel:
            # Gera um kernel gaussiano do tamanho pedido.
            sigma = max(tamanho_kernel / 6.0, 0.8)
            kernel = gerar_gaussiano(tamanho_kernel, sigma=sigma)

            tempo_seq: float | None = None

            # Sequencial: so roda em imagens pequenas (acima disso e lenta demais).
            if tamanho_imagem <= pular_seq_acima_de:
                tempo_seq = _medir_tempo_ms(
                    convolucao_sequencial, img, kernel, n_repeticoes
                )
                linhas.append(
                    {
                        "tamanho_imagem": tamanho_imagem,
                        "tamanho_kernel": tamanho_kernel,
                        "implementacao": "sequencial",
                        "tempo_ms": tempo_seq,
                        "speedup_vs_seq": 1.0,
                        "throughput_mpx_s": megapixels / (tempo_seq / 1000.0),
                    }
                )

            # CPU paralela (Numba).
            tempo_cpu = _medir_tempo_ms(
                convolucao_cpu_paralela, img, kernel, n_repeticoes
            )
            linhas.append(
                {
                    "tamanho_imagem": tamanho_imagem,
                    "tamanho_kernel": tamanho_kernel,
                    "implementacao": "cpu_paralela",
                    "tempo_ms": tempo_cpu,
                    # Quantas vezes mais rapida que a sequencial.
                    "speedup_vs_seq": (
                        tempo_seq / tempo_cpu if tempo_seq is not None else np.nan
                    ),
                    "throughput_mpx_s": megapixels / (tempo_cpu / 1000.0),
                }
            )

            # GPU (CuPy), so se tiver placa disponivel.
            if tem_gpu:
                tempo_gpu = _medir_tempo_ms(
                    convolucao_gpu, img, kernel, n_repeticoes
                )
                linhas.append(
                    {
                        "tamanho_imagem": tamanho_imagem,
                        "tamanho_kernel": tamanho_kernel,
                        "implementacao": "gpu",
                        "tempo_ms": tempo_gpu,
                        "speedup_vs_seq": (
                            tempo_seq / tempo_gpu if tempo_seq is not None else np.nan
                        ),
                        "throughput_mpx_s": megapixels / (tempo_gpu / 1000.0),
                    }
                )

    # Junta tudo numa tabela.
    df = pd.DataFrame(
        linhas,
        columns=[
            "tamanho_imagem",
            "tamanho_kernel",
            "implementacao",
            "tempo_ms",
            "speedup_vs_seq",
            "throughput_mpx_s",
        ],
    )

    _salvar_csv(df)
    return df


def _salvar_csv(df: pd.DataFrame) -> str:
    # Salva a tabela num CSV com data e hora no nome.
    os.makedirs(_PASTA_RESULTADOS, exist_ok=True)
    nome = f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    caminho = os.path.join(_PASTA_RESULTADOS, nome)
    df.to_csv(caminho, index=False)
    print(f"Resultados salvos em: {caminho}")
    return caminho
