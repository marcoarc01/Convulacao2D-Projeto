# Os filtros (kernels) usados na convolucao e um gerador de gaussiano.

from __future__ import annotations

import numpy as np


def gerar_gaussiano(tamanho: int, sigma: float) -> np.ndarray:
    # Cria um kernel gaussiano de borramento, ja normalizado (soma = 1).
    if tamanho % 2 == 0:
        raise ValueError(
            f"O tamanho do kernel deve ser ímpar, mas foi recebido {tamanho}."
        )

    # Eixo centrado no meio, ex. tamanho=5 -> [-2, -1, 0, 1, 2].
    centro = tamanho // 2
    eixo = np.arange(tamanho, dtype=np.float32) - centro
    coord_x, coord_y = np.meshgrid(eixo, eixo)

    # Aplica a formula da gaussiana e divide pela soma pra preservar o brilho.
    kernel = np.exp(-(coord_x**2 + coord_y**2) / (2.0 * sigma**2))
    kernel /= kernel.sum()

    return kernel.astype(np.float32)


# Filtros classicos de processamento de imagem, todos float32.
KERNELS: dict[str, np.ndarray] = {
    # Devolve a imagem igual: serve pra testar se a conta esta certa.
    "identidade": np.array(
        [[0.0, 0.0, 0.0],
         [0.0, 1.0, 0.0],
         [0.0, 0.0, 0.0]],
        dtype=np.float32,
    ),
    # Media 3x3: borra de forma uniforme.
    "box_blur": np.full((3, 3), 1.0 / 9.0, dtype=np.float32),
    # Borramento mais suave, com pesos gaussianos.
    "gaussiano_5x5": gerar_gaussiano(5, sigma=1.0),
    # Acha bordas verticais.
    "sobel_x": np.array(
        [[-1.0, 0.0, 1.0],
         [-2.0, 0.0, 2.0],
         [-1.0, 0.0, 1.0]],
        dtype=np.float32,
    ),
    # Acha bordas horizontais.
    "sobel_y": np.array(
        [[-1.0, -2.0, -1.0],
         [0.0, 0.0, 0.0],
         [1.0, 2.0, 1.0]],
        dtype=np.float32,
    ),
    # Realca bordas (mudancas bruscas de intensidade).
    "laplaciano": np.array(
        [[0.0, 1.0, 0.0],
         [1.0, -4.0, 1.0],
         [0.0, 1.0, 0.0]],
        dtype=np.float32,
    ),
    # Deixa a imagem mais nitida.
    "sharpen": np.array(
        [[0.0, -1.0, 0.0],
         [-1.0, 5.0, -1.0],
         [0.0, -1.0, 0.0]],
        dtype=np.float32,
    ),
}
