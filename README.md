# Convolução 2D Paralela — CPU vs GPU

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marcoarc01/Convulacao2D-Projeto/blob/main/demo.ipynb)

Demonstração ao vivo da diferença de desempenho entre três implementações de convolução 2D em imagens grayscale: sequencial (Python puro), paralela em CPU (Numba) e paralela em GPU (CuPy).

## Informações

- **Instituição:** Universidade Católica de Pernambuco (UNICAP)
- **Curso:** Ciência da Computação
- **Disciplina:** Programação Paralela e Distribuída
- **Professor:** Leonardo Cavalcanti
- **Integrantes do grupo:** Marco Antonio, Pedro Felipe, Rondon Guilherme, Maria Clara, Luiz Gustavo

## Objetivo

Comparar, de forma didática e visualmente impactante, como diferentes estratégias de paralelização afetam o tempo de execução da convolução 2D, identificando o **ponto de cruzamento (cross-over)** a partir do qual a GPU passa a compensar — incluindo o impacto do *overhead* de transferência de memória entre CPU e GPU.

## As três implementações

| Implementação | Tecnologia | Como paraleliza | Quando brilha |
|---|---|---|---|
| `convolucao_sequencial` | Python puro (4 laços) | Não paraleliza (baseline) | Nunca — serve de referência |
| `convolucao_cpu_paralela` | Numba `@njit(parallel=True)` | `prange` sobre as linhas, multi-thread na CPU | Imagens pequenas e médias |
| `convolucao_gpu` | CuPy (CUDA) | Milhares de threads na GPU | Imagens grandes |

Todas usam a mesma definição (correlação 2D, bordas mantidas em zero) e retornam uma imagem com o mesmo `shape` da entrada, garantindo uma comparação justa e resultados numericamente equivalentes.

## Como rodar no Colab (recomendado)

1. Clique no badge **Open in Colab** no topo deste README.
2. Ative a GPU:

   ```text
   Ambiente de Execução > Alterar o tipo de ambiente de execução > T4 GPU > Salvar > Executar tudo
   ```

3. Execute todas as células (`executar tudo`). O notebook clona o repositório, instala o que falta, valida as implementações e gera os gráficos automaticamente.

## Como rodar localmente

> A versão GPU exige uma placa NVIDIA com CUDA. Sem GPU, as versões sequencial e de CPU funcionam normalmente; a de GPU é ignorada.

```bash
git clone https://github.com/marcoarc01/Convulacao2D-Projeto.git
cd Convulacao2D-Projeto
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
# Opcional, apenas com GPU NVIDIA + CUDA 12:
pip install cupy-cuda12x
pip install cupy-cuda12x[ctk]
jupyter notebook demo.ipynb
```

`cupy` **não** está em `requirements.txt` de propósito: instalá-lo em máquinas sem CUDA causa erros. Instale-o apenas onde houver GPU.

## Estrutura do projeto

```text
.
├── README.md
├── requirements.txt
├── demo.ipynb
├── src/
│   ├── __init__.py
│   ├── implementacoes.py
│   ├── kernels.py
│   ├── benchmark.py
│   └── visualizacao.py
└── resultados/
```

## O que cada parte faz

### `implementacoes.py`

É o coração do projeto: tem as três versões da convolução 2D, todas com a mesma conta, mudando só a forma de paralelizar.

- `convolucao_sequencial`: Python puro com quatro laços aninhados. É a versão lenta, sem paralelismo — serve de referência (*baseline*) para comparar as outras.
- `convolucao_cpu_paralela`: mesma lógica, mas compilada pela Numba e com o laço das linhas dividido entre os núcleos da CPU (`prange`).
- `convolucao_gpu`: usa o CuPy para rodar na GPU. Sobe a imagem para a placa, calcula somando a imagem inteira deslocada para cada posição do kernel, e traz o resultado de volta.
- `convolucao_gpu_detalhada`: faz o mesmo da versão GPU, mas cronometra cada etapa separada (copiar para a GPU, calcular, copiar de volta) para mostrar o custo das transferências de memória.

### `kernels.py`

Guarda os filtros usados na convolução. Tem um dicionário `KERNELS` com os filtros clássicos (box blur, gaussiano, sobel, laplaciano, sharpen e identidade) e a função `gerar_gaussiano`, que cria um kernel de borramento de qualquer tamanho, já normalizado para não alterar o brilho da imagem.

### `benchmark.py`

Faz a medição de desempenho. A função `rodar_benchmark` testa cada combinação de tamanho de imagem, tamanho de kernel e implementação, mede o tempo (usando a mediana de várias repetições, com um *warm-up* antes para não contar o custo de compilar/iniciar), calcula o *speedup* em relação à sequencial e a vazão (megapixels por segundo). No fim, junta tudo numa tabela e salva em CSV na pasta `resultados/`.

### `visualizacao.py`

Transforma os resultados em gráficos com o Matplotlib. São quatro: `plotar_filtros` (mostra o efeito visual de cada filtro), `plotar_tempos` (barras do tempo por tamanho de imagem), `plotar_speedup` (quantas vezes CPU e GPU são mais rápidas que a sequencial) e `plotar_overhead_gpu` (quanto do tempo da GPU foi conta de verdade e quanto foi só cópia de dados). Cada gráfico é exibido e salvo em PNG.

## Resultados esperados

- A **CPU paralela** é várias vezes mais rápida que a sequencial já em imagens pequenas.
- A **GPU** tende a perder em imagens pequenas (o custo de transferência domina) e a vencer com folga em imagens grandes.
- Existe um **ponto de cruzamento**: o tamanho de imagem a partir do qual a GPU se torna a melhor opção.
