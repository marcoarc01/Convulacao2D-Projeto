# As tres versoes da convolucao 2D: sequencial, CPU paralela e GPU.

from __future__ import annotations

import numpy as np
from numba import njit, prange

# Tenta importar o CuPy; se a maquina nao tiver GPU/CUDA, segue sem ele.
try:
    import cupy as cp

    _CUPY_IMPORTADO = True
except Exception:
    cp = None
    _CUPY_IMPORTADO = False


# 1. Versao sequencial em Python puro (a mais lenta, serve de referencia).
def convolucao_sequencial(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    altura, largura = img.shape
    altura_k, largura_k = kernel.shape
    deslocamento_i = altura_k // 2
    deslocamento_j = largura_k // 2

    saida = np.zeros((altura, largura), dtype=np.float32)

    # Passa por cada pixel interno onde o kernel cabe inteiro.
    for i in range(deslocamento_i, altura - deslocamento_i):
        for j in range(deslocamento_j, largura - deslocamento_j):
            acumulador = 0.0
            # Multiplica cada peso do kernel pelo pixel embaixo dele e soma.
            for ki in range(altura_k):
                for kj in range(largura_k):
                    linha = i - deslocamento_i + ki
                    coluna = j - deslocamento_j + kj
                    acumulador += img[linha, coluna] * kernel[ki, kj]
            saida[i, j] = acumulador

    return saida


# 2. Mesma conta, mas dividindo as linhas entre os nucleos da CPU (Numba).
@njit(parallel=True)
def convolucao_cpu_paralela(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    altura, largura = img.shape
    altura_k, largura_k = kernel.shape
    deslocamento_i = altura_k // 2
    deslocamento_j = largura_k // 2

    saida = np.zeros((altura, largura), dtype=np.float32)

    # prange divide o laco das linhas entre as threads da CPU.
    for i in prange(deslocamento_i, altura - deslocamento_i):
        for j in range(deslocamento_j, largura - deslocamento_j):
            acumulador = 0.0
            for ki in range(altura_k):
                for kj in range(largura_k):
                    linha = i - deslocamento_i + ki
                    coluna = j - deslocamento_j + kj
                    acumulador += img[linha, coluna] * kernel[ki, kj]
            saida[i, j] = acumulador

    return saida


# 3. Versao GPU usando CuPy.
def gpu_disponivel() -> bool:
    # Diz se da pra usar a GPU (CuPy importado e tem dispositivo CUDA).
    if not _CUPY_IMPORTADO:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _convolucao_gpu_nucleo(img_gpu: "cp.ndarray", kernel_gpu: "cp.ndarray") -> "cp.ndarray":
    # Faz a convolucao com os dados que ja estao na GPU.
    altura, largura = img_gpu.shape
    altura_k, largura_k = kernel_gpu.shape
    deslocamento_i = altura_k // 2
    deslocamento_j = largura_k // 2

    # Tamanho da regiao interna (onde o kernel cabe inteiro).
    altura_interna = altura - 2 * deslocamento_i
    largura_interna = largura - 2 * deslocamento_j

    saida_gpu = cp.zeros((altura, largura), dtype=cp.float32)

    # Em vez de varrer pixel a pixel, soma a imagem inteira deslocada para
    # cada posicao do kernel: bem mais rapido na GPU.
    for ki in range(altura_k):
        for kj in range(largura_k):
            saida_gpu[
                deslocamento_i:deslocamento_i + altura_interna,
                deslocamento_j:deslocamento_j + largura_interna,
            ] += (
                img_gpu[ki:ki + altura_interna, kj:kj + largura_interna]
                * kernel_gpu[ki, kj]
            )

    return saida_gpu


def convolucao_gpu(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    # Recebe arrays NumPy, manda pra GPU, calcula e traz o resultado de volta.
    if not gpu_disponivel():
        raise RuntimeError(
            "GPU não disponível. Execute no Google Colab com runtime de GPU ativado."
        )

    # Sobe a imagem e o kernel para a memoria da GPU.
    img_gpu = cp.asarray(np.ascontiguousarray(img, dtype=np.float32))
    kernel_gpu = cp.asarray(np.ascontiguousarray(kernel, dtype=np.float32))

    saida_gpu = _convolucao_gpu_nucleo(img_gpu, kernel_gpu)

    # Traz o resultado de volta pra CPU como array NumPy.
    return cp.asnumpy(saida_gpu)


def convolucao_gpu_detalhada(img: np.ndarray, kernel: np.ndarray) -> dict:
    # Igual a versao GPU, mas cronometra cada etapa pra mostrar o custo das copias.
    if not gpu_disponivel():
        raise RuntimeError(
            "GPU não disponível. Execute no Google Colab com runtime de GPU ativado."
        )

    img_cpu = np.ascontiguousarray(img, dtype=np.float32)
    kernel_cpu = np.ascontiguousarray(kernel, dtype=np.float32)

    # Eventos da CUDA pra marcar inicio e fim de cada fase.
    inicio_h2d = cp.cuda.Event()
    fim_h2d = cp.cuda.Event()
    inicio_computacao = cp.cuda.Event()
    fim_computacao = cp.cuda.Event()
    inicio_d2h = cp.cuda.Event()
    fim_d2h = cp.cuda.Event()

    # Fase 1: copia da CPU para a GPU.
    inicio_h2d.record()
    img_gpu = cp.asarray(img_cpu)
    kernel_gpu = cp.asarray(kernel_cpu)
    fim_h2d.record()

    # Fase 2: a conta em si, na GPU.
    inicio_computacao.record()
    saida_gpu = _convolucao_gpu_nucleo(img_gpu, kernel_gpu)
    fim_computacao.record()

    # Fase 3: copia do resultado da GPU de volta pra CPU.
    inicio_d2h.record()
    resultado = cp.asnumpy(saida_gpu)
    fim_d2h.record()

    # Espera tudo terminar antes de ler os tempos.
    fim_d2h.synchronize()

    return {
        "resultado": resultado,
        "tempo_transferencia_h2d_ms": float(
            cp.cuda.get_elapsed_time(inicio_h2d, fim_h2d)
        ),
        "tempo_computacao_ms": float(
            cp.cuda.get_elapsed_time(inicio_computacao, fim_computacao)
        ),
        "tempo_transferencia_d2h_ms": float(
            cp.cuda.get_elapsed_time(inicio_d2h, fim_d2h)
        ),
        "tempo_total_ms": float(cp.cuda.get_elapsed_time(inicio_h2d, fim_d2h)),
    }
