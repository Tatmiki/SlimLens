# SlimLens: CBIR com seleção automática de parâmetros de realce e indexação em Slim-Tree

Projeto final de Processamento de Imagens (UNIR, 2026) · João Henrique Vieira do Carmo

---

## 1. Visão geral

### 1.1 Objetivo

Construir e avaliar um método de recuperação de imagens por conteúdo (CBIR) em que:

1. as imagens passam por um **realce** antes da extração de características;
2. os **parâmetros do realce (θ)** são escolhidos automaticamente por um critério calculado no espaço de características (separação entre classes), usando apenas um subconjunto de seleção;
3. os vetores de características são indexados numa **Slim-Tree** (biblioteca Arboretum, GBdI/ICMC-USP);
4. a eficácia e o custo da recuperação são medidos num conjunto de teste separado e comparados entre condições (sem realce, HE, CLAHE padrão, CLAHE escolhido, gama padrão, gama escolhida).

### 1.2 Pergunta de pesquisa

Escolher os parâmetros do realce por um critério de separabilidade no espaço métrico produz recuperação melhor (P@k, mAP) e/ou mais barata (cálculos de distância, acessos a disco) do que usar os parâmetros padrão da literatura ou não realçar?

### 1.3 Produto computacional

Uma aplicação local que permite:

- carregar uma base classificada (pasta com uma subpasta por classe);
- escolher os realces e extratores;
- rodar a seleção automática de parâmetros e visualizar o resultado antes de confirmar;
- construir a Slim-Tree;
- fazer consultas k-NN e por abrangência (range query);
- rodar um benchmark com todas as consultas do conjunto de teste e exportar os resultados.

---

## 2. Arquitetura

```
┌──────────────────────────── Python ────────────────────────────┐
│                                                                 │
│  Interface (Streamlit)                                          │
│      │                                                          │
│      ▼                                                          │
│  dataset ──► enhance ──► features ──► selection ──► benchmark   │
│  (pasta,     (HE,        (Haralick,   (silhueta,    (P@k, mAP,  │
│   divisão)    CLAHE,      LBP,         ρ, F(θ))      P×R, custo) │
│               gama)       histograma)                  │        │
│                                                        ▼        │
│                                      index.py (wrapper Python)  │
└────────────────────────────────────────────────┬───────────────┘
                                                 │ pybind11
┌──────────────────────────── C++ ───────────────┴───────────────┐
│  módulo _slimtree  ──►  Arboretum (stSlimTree, page managers,   │
│                          avaliador de distância com contagem)   │
└─────────────────────────────────────────────────────────────────┘
```

### 2.1 Divisão de responsabilidades

|Camada|Linguagem|Responsabilidade|
|---|---|---|
|Pipeline de imagens|Python|Leitura da base, divisão, realce, extração, normalização, cache|
|Seleção de parâmetros|Python|Grade de θ, critério F(θ), validação do critério|
|Índice métrico|C++ (Arboretum)|Construção da Slim-Tree, k-NN, range query, contadores de custo|
|Ponte|C++ (pybind11)|Expor a Slim-Tree como módulo Python|
|Benchmark e estatística|Python|Métricas de recuperação, testes estatísticos, gráficos, CSV|
|Interface|Python (Streamlit)|Fluxo interativo|

---

## 3. Tecnologias e bibliotecas

### 3.1 Python (3.11 ou 3.12)

|Biblioteca|Uso|
|---|---|
|`numpy`|Vetores, matrizes, I/O binário (`.npy`, `.npz`)|
|`opencv-python`|Leitura de imagens, `cv2.equalizeHist` (HE), `cv2.createCLAHE` (CLAHE), redimensionamento|
|`scikit-image`|`feature.local_binary_pattern` (LBP), `exposure.adjust_gamma` (gama)|
|`mahotas`|`features.haralick` (13 características de Haralick por direção)|
|`scikit-learn`|`StratifiedShuffleSplit`, `StandardScaler`, `silhouette_score`, `pairwise_distances`|
|`scipy`|`stats.wilcoxon`, `stats.friedmanchisquare`, `stats.spearmanr`|
|`scikit-posthocs`|Pós-teste de Nemenyi após Friedman|
|`pandas`|Tabelas de resultados e exportação CSV|
|`matplotlib`|Curvas P×R, histogramas, gráficos do relatório|
|`joblib`|Paralelizar realce e extração por imagem|
|`imagehash`|Detecção opcional de quase-duplicatas antes da divisão|
|`streamlit`|Interface|
|`pytest`|Testes|
|`pybind11`, `scikit-build-core`|Compilar o módulo C++ como pacote Python|

Por que OpenCV para o CLAHE: a escala do `clipLimit` do OpenCV (ex.: 2,0) é a usada na maior parte da literatura de raio-X de tórax. No `scikit-image`, o `clip_limit` é normalizado entre 0 e 1, o que dificulta a comparação com trabalhos anteriores.

Por que `mahotas` para Haralick: entrega as 13 características clássicas por direção. O `graycoprops` do `scikit-image` cobre um subconjunto menor.

### 3.2 C++

|Componente|Uso|
|---|---|
|Arboretum (GBdI)|Slim-Tree, page managers, avaliadores de distância|
|pybind11|Ponte C++ ↔ Python|
|CMake (≥ 3.20)|Build|
|Compilador C++17|g++ ou clang|

### 3.3 Interface: por que Streamlit

- Tudo em Python, sem camada web separada.
- Componentes prontos para imagens lado a lado, tabelas, gráficos, barras de progresso e botões.
- Roda localmente com `streamlit run app.py`.

Limitações conhecidas e contorno:

- não há seletor nativo de pastas → o caminho da base é digitado num campo de texto;
- o script reexecuta a cada interação → guardar a árvore e os vetores em `st.session_state` e usar `st.cache_data` / `st.cache_resource` para cálculos caros.

---

## 4. Estrutura do repositório

```
cbir-realce/
├── pyproject.toml
├── README.md
├── config/
│   └── default.json              # grades de θ, extratores, k, λ, sementes
├── src/cbir_realce/
│   ├── __init__.py
│   ├── dataset.py                # leitura da pasta, divisão estratificada, deduplicação
│   ├── enhance.py                # HE, CLAHE, gama (interface comum)
│   ├── features.py               # Haralick, LBP, histograma; normalização
│   ├── cache.py                  # cache de vetores por (realce, θ, extrator)
│   ├── profiles.py               # salvar/carregar perfis de parâmetros e checar compatibilidade
│   ├── criteria.py               # silhueta, razão intra/inter, ρ, F(θ)
│   ├── selection.py              # busca na grade, validação do critério
│   ├── index.py                  # wrapper Python sobre o módulo _slimtree
│   ├── retrieval_metrics.py      # P@k, R@k, AP, mAP, curvas P×R
│   ├── benchmark.py              # roda consultas e coleta métricas
│   ├── experiment.py             # modo experimento (todas as condições)
│   ├── stats.py                  # Wilcoxon, Friedman, Nemenyi, Spearman
│   └── app.py                    # interface Streamlit
├── cpp/
│   ├── CMakeLists.txt
│   ├── arboretum/                # código da Arboretum (fornecido pelo GBdI)
│   └── slimtree_bindings.cpp     # módulo pybind11
├── tests/
│   ├── test_enhance.py
│   ├── test_features.py
│   ├── test_criteria.py
│   ├── test_metrics.py
│   ├── test_profiles.py
│   └── test_index.py
├── profiles/                     # perfis de parâmetros salvos (reutilizáveis)
│   └── covid_haralick_s42/
│       ├── profile.json
│       ├── split.csv
│       └── scaler_haralick_clahe.npz
└── runs/                         # saídas de cada execução (não versionar)
    └── 2027-03-10_1530/
        ├── config.json
        ├── split.csv
        ├── selection_grid.csv
        ├── theta.json
        ├── features/
        ├── benchmark/
        └── figures/
```

---

## 5. Dados

### 5.1 Base

- **Principal:** COVID-19 Radiography Database (Kaggle), 21.165 imagens PNG 299×299 em tons de cinza, 4 classes: COVID (3.616), Lung_Opacity (6.012), Normal (10.192) e Viral Pneumonia (1.345). É a mesma base usada por Marcacini, Oliveira e Traina (2023) e por Carmo e Watanabe (2026), o que permite comparar os resultados com esses trabalhos.
- **Bases de generalização (depois do núcleo):** bases de CBIR clássicas, usadas só para verificar se o procedimento de seleção de parâmetros funciona fora do raio-X. A primeira candidata é a Corel-1K (Wang), com 1.000 imagens JPEG coloridas de 384×256 ou 256×384 em 10 classes de 100 imagens cada (Wang; Li; Wiederhold, 2001). Ver a seção 5.6.
- **Opcional:** COVID-QU-Ex (33.920 imagens, com máscaras pulmonares), só se a extensão de realce restrito à ROI pulmonar entrar no escopo.

### 5.2 Formato de entrada da aplicação

```
base/
├── COVID/
│   ├── img001.png
│   └── ...
├── Lung_Opacity/
├── Normal/
└── Viral Pneumonia/
```

O nome de cada subpasta é o rótulo da classe. Extensões aceitas: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`.

### 5.3 Pré-processamento comum (igual para todas as condições)

1. Converter para tons de cinza, 8 bits.
2. Redimensionar para 256 × 256, com interpolação de área.
3. Nenhuma outra alteração antes do realce.

### 5.4 Desbalanceamento e tamanho

A classe Viral Pneumonia tem bem menos imagens que Normal. Opções:

- usar a base inteira e reportar métricas por classe e macro (média entre classes);
- ou amostrar um subconjunto balanceado (ex.: 1.000 imagens por classe) para os experimentos principais.

Recomendação: subconjunto balanceado para o desenvolvimento e a seleção de parâmetros; base inteira num experimento final.

### 5.5 Quase-duplicatas

Antes da divisão, calcular `imagehash.phash` de cada imagem e agrupar as imagens com distância de Hamming ≤ 2. Imagens do mesmo grupo vão para o mesmo lado da divisão, para que uma imagem de teste não tenha uma cópia quase idêntica na árvore.

### 5.6 Bases coloridas (Corel)

O pipeline foi pensado para imagens em tons de cinza. Para a Corel e outras bases coloridas:

- **Realce na luminância:** converter RGB para Lab (`cv2.cvtColor(img, cv2.COLOR_BGR2LAB)`), aplicar HE, CLAHE ou gama só no canal L e voltar para RGB. Aplicar o realce em cada canal RGB separadamente distorce as cores e não é recomendado.
- **Extratores:** Haralick e LBP sobre o canal L. Como as classes da Corel são semânticas (praias, ônibus, flores, cavalos...), a cor pesa muito, então vale incluir um histograma de cor em HSV (por exemplo, 8 × 4 × 4 = 128 bins) como extrator adicional só para essas bases.
- **Tamanho:** redimensionar para 256 × 256. A distorção de proporção é aceitável porque os descritores são estatísticas de textura e cor, não de forma.
- **Divisão e deduplicação:** iguais às da base principal. Com 100 imagens por classe, a seleção fica com 60 por classe, o que ainda permite calcular silhueta e P@10.
- **Leitura dos resultados:** os números absolutos não são comparáveis com os do raio-X. A pergunta nessas bases é só se o θ escolhido pelo critério continua melhor (ou não) que o padrão da literatura e se a correlação entre F(θ) e P@10 se mantém.

A aplicação detecta automaticamente se a base é colorida (imagens com 3 canais e canais diferentes entre si) e oferece a opção "realce na luminância" na página de configuração.

---

## 6. Divisão dos dados (sem vazamento)

```
Base (após deduplicação)
├── Seleção (60%)
│   ├── Seleção-treino   (75% da seleção)  → calcular F(θ)
│   └── Seleção-valid.   (25% da seleção)  → validar o critério (Spearman)
└── Teste (40%)                             → consultas do benchmark
```

- Divisão estratificada por classe (`StratifiedShuffleSplit`), com semente fixa gravada em `config.json`.
- Lista de arquivos de cada parte gravada em `split.csv`.
- As imagens de teste **nunca** participam da escolha de θ nem do cálculo da normalização (média e desvio do z-score).

### 6.1 Protocolo do índice no benchmark

Implementar os dois protocolos e escolher um como principal no artigo:

- **Protocolo A (principal):** a árvore contém as imagens de seleção; as consultas são as imagens de teste.
- **Protocolo B (comparável a Marcacini, Oliveira e Traina, 2023, e a Carmo e Watanabe, 2026):** a árvore contém todas as imagens; cada imagem de teste é consultada e o próprio resultado é removido da resposta.

---

## 7. Realces

Interface comum em `enhance.py`:

```python
class Enhancer(Protocol):
    name: str
    param_grid: list[dict]          # vazio para métodos sem parâmetros
    default_params: dict
    def apply(self, img: np.ndarray, **params) -> np.ndarray: ...
```

|Realce|Implementação|Parâmetros|Grade de busca|Padrão da literatura|
|---|---|---|---|---|
|Nenhum|identidade|—|—|—|
|HE|`cv2.equalizeHist`|—|—|—|
|CLAHE|`cv2.createCLAHE(clipLimit, tileGridSize)`|clip, grade|clip ∈ {1, 2, 3, 4} × grade ∈ {4×4, 8×8, 16×16} → 12 combinações|clip 2, 8×8|
|Gama|`skimage.exposure.adjust_gamma`|γ|12 valores: {0,40; 0,50; 0,60; 0,70; 0,80; 0,90; 1,10; 1,25; 1,40; 1,60; 1,80; 2,00}|γ = 1 equivale a sem realce; usar γ = 0,8 como padrão de comparação|

Mesmo número de combinações para CLAHE e gama (12), para que nenhum método seja favorecido por ter sido mais explorado.

Regra: θ é sempre global (fixo para toda a base) e nunca depende do rótulo da imagem. A mesma transformação é aplicada a qualquer imagem de consulta.

---

## 8. Extratores de características

|Extrator|Implementação|Configuração|Dimensão|Papel|
|---|---|---|---|---|
|Haralick|`mahotas.features.haralick(img, return_mean=False)`|4 direções (0°, 45°, 90°, 135°), distância 1, imagem quantizada em 64 níveis|13 × 4 = 52|Principal: sensível ao contraste local, que é o que o realce altera|
|LBP uniforme|`skimage.feature.local_binary_pattern(img, P=8, R=1, method="nri_uniform")` + histograma|P = 8, R = 1|59|Controle: quase invariante a transformações monotônicas de intensidade|
|Histograma de níveis de cinza|`np.histogram`|64 bins, normalizado|64|Opcional: ilustra o "achatamento" causado pela HE|

### 8.1 Normalização

- z-score por dimensão com `StandardScaler`, ajustado **somente** no conjunto usado para construir o índice (seleção-treino na busca de θ; seleção completa no benchmark).
- O mesmo `scaler` é aplicado às consultas.
- Salvar o `scaler` (média e desvio) junto com θ.

### 8.2 Distância

- Distância Euclidiana (L2) como principal; L1 como alternativa. Ambas são métricas, condição necessária para a Slim-Tree.

### 8.3 Cuidados esperados

- Após HE global, o histograma de níveis de cinza de todas as imagens fica quase plano. Esse extrator tende a perder poder de discriminação nessa condição.
- HE e gama são transformações monotônicas, então devem alterar pouco o LBP. Se o LBP mudar bastante, é sinal de que o realce mexeu na estrutura local (caso do CLAHE).

---

## 9. Seleção de parâmetros

### 9.1 Critério

Calculado no conjunto seleção-treino, sobre os vetores já normalizados:

- **S(θ):** silhueta média (`silhouette_score`, distância Euclidiana). Alternativa: 1 − razão intra/interclasse.
- **ρ(θ):** dimensionalidade intrínseca, ρ = μ² ÷ (2 · σ²), onde μ e σ² são a média e a variância das distâncias entre pares. Calcular numa amostra aleatória de 200.000 pares para baratear.
- **ρ0:** ρ da condição sem realce.
- **F(θ) = S(θ) − λ · max(0, ρ(θ) − ρ0)**

O valor padrão é λ = 0, ou seja, só separação. Nesse caso ρ é calculado e reportado, mas não pune. O λ é configurável para o experimento de extensão.

### 9.2 Razão intra/interclasse (reportada sempre)

R(θ) = média das distâncias entre imagens da mesma classe ÷ média das distâncias entre imagens de classes diferentes. Quanto menor, melhor. Reportada por classe e global.

### 9.3 Algoritmo

```
para cada realce parametrizável:
    para cada θ na grade:
        vetores = extrair(realçar(seleção_treino, θ))        # com cache
        scaler  = ajustar_zscore(vetores)
        V       = scaler.transform(vetores)
        S, R, ρ = silhueta(V), razão(V), dim_intrínseca(V)
        F       = S − λ · max(0, ρ − ρ0)
        P10_val = P@10 de seleção_valid contra seleção_treino   # para validar o critério
        gravar linha em selection_grid.csv
    θ* = argmax F
    spearman(F, P10_val) → gravar em theta.json
```

### 9.4 Validação do critério

Para cada realce, calcular a correlação de Spearman entre F(θ) e P@10 na seleção-validação ao longo das 12 combinações:

- correlação alta e positiva indica que o critério é um bom substituto da eficácia de recuperação;
- correlação baixa é um resultado a reportar, e não um erro.

### 9.5 Cache

Chave: `(realce, θ, extrator, hash da lista de imagens)`. Valor: matriz de vetores em `.npy`. Evita recalcular ao reabrir a aplicação ou repetir experimentos.

### 9.6 Perfis de parâmetros (salvar e carregar)

Objetivo: não refazer a seleção automática a cada uso, sem perder a validade dos resultados. Salvar só os valores de θ não basta. θ foi escolhido para uma base, uma divisão, um extrator e um critério específicos, e esse contexto precisa ir junto.

#### 9.6.1 Três níveis de reaproveitamento

|Nível|O que evita refazer|Onde fica|Tamanho|
|---|---|---|---|
|Perfil de parâmetros|A seleção automática inteira|`profiles/<nome>/`|Poucos KB|
|Cache de vetores por θ|Reextrair características ao repetir a seleção com outro critério ou λ|`cache/` (seção 9.5)|Alguns MB por combinação|
|Índice salvo em disco (opcional)|Reconstruir a Slim-Tree|`runs/<data>/index/`, via `stPlainDiskPageManager`|Proporcional à base|

O perfil é o essencial. O índice salvo é opcional, porque reconstruir a árvore com alguns milhares de vetores é rápido.

#### 9.6.2 Conteúdo do perfil

Uma pasta por perfil com três arquivos:

- `profile.json`: θ escolhido e o contexto da escolha;
- `split.csv`: a divisão seleção/teste usada (lista de arquivos e parte de cada um);
- `scaler_<extrator>_<realce>.npz`: média e desvio do z-score ajustados na seleção.

Exemplo de `profile.json`:

```json
{
  "versao_perfil": 1,
  "nome": "covid_haralick_s42",
  "criado_em": "2027-03-10T15:30:00-03:00",
  "base": {
    "caminho": "C:/dados/covid19_radiography",
    "classes": ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"],
    "n_imagens": 4000,
    "hash_lista_arquivos": "a3f9...",
    "redimensionamento": [256, 256],
    "subconjunto_balanceado": 1000,
    "deduplicacao": true
  },
  "divisao": { "semente": 42, "selecao": 0.6, "selecao_valid": 0.25, "arquivo": "split.csv" },
  "extrator": { "nome": "haralick", "niveis": 64, "direcoes": [0, 45, 90, 135], "distancia_glcm": 1 },
  "distancia": "l2",
  "criterio": { "nome": "silhueta", "lambda": 0.0, "pares_amostrados_rho": 200000 },
  "realces": {
    "clahe": {
      "grade_busca": { "clip": [1, 2, 3, 4], "grade": [4, 8, 16] },
      "theta": { "clip": 3.0, "grade": 8 },
      "F": 0.142, "S": 0.142, "rho": 4.87, "rho0": 4.61,
      "spearman_F_P10": 0.81,
      "origem": "automatica",
      "scaler": "scaler_haralick_clahe.npz"
    },
    "gama": {
      "grade_busca": { "gamma": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.25, 1.4, 1.6, 1.8, 2.0] },
      "theta": { "gamma": 0.7 },
      "F": 0.118, "S": 0.118, "rho": 4.70, "rho0": 4.61,
      "spearman_F_P10": 0.64,
      "origem": "automatica",
      "scaler": "scaler_haralick_gama.npz"
    }
  },
  "versoes": { "python": "3.12", "opencv": "4.x", "mahotas": "1.4.x", "scikit-image": "0.2x", "scikit-learn": "1.x" }
}
```

Os valores numéricos acima são ilustrativos.

O `hash_lista_arquivos` é calculado sobre a lista ordenada de pares (caminho relativo, tamanho do arquivo). Isso identifica a base sem precisar ler o conteúdo de todas as imagens. Opcionalmente, um hash do conteúdo de uma amostra de imagens reforça a verificação.

#### 9.6.3 Verificação de compatibilidade ao carregar

`profiles.check_compatibility(perfil, base_atual, config_atual)` devolve um nível e uma lista de mensagens:

|Situação|Nível|O que a aplicação faz|
|---|---|---|
|Mesma base (hash igual), mesmo extrator, mesmo pré-processamento|Verde|Carrega θ, split e scaler; libera indexação e benchmark|
|Mesma base, extrator ou pré-processamento diferente|Amarelo|Avisa que θ foi escolhido com outra configuração; permite usar, mas registra no benchmark como `"theta_transferido": true`|
|Base diferente (hash diferente)|Amarelo|Avisa que os parâmetros estão sendo transferidos de outra base; consultas liberadas; benchmark marcado como "parâmetros transferidos"|
|Mesma base, mas o usuário pede uma divisão diferente da do perfil|Vermelho|Bloqueia o benchmark ou obriga a reutilizar o `split.csv` do perfil. Outra divisão colocaria imagens da seleção antiga no teste (vazamento)|
|`versao_perfil` desconhecida ou arquivos faltando|Vermelho|Não carrega e explica o que falta|

Regra central: se o perfil for usado num benchmark sobre a mesma base, a divisão é sempre a do `split.csv` do perfil.

#### 9.6.4 Funções em `profiles.py`

```python
def save_profile(path, base_info, split_df, extractor_cfg, criterion_cfg,
                 selection_results, scalers) -> None: ...
def load_profile(path) -> Profile: ...
def check_compatibility(profile, base_info, config) -> tuple[str, list[str]]:  # "verde" | "amarelo" | "vermelho"
    ...
def list_profiles(root="profiles/") -> list[ProfileSummary]: ...
```

#### 9.6.5 Registro nos resultados

Todo `benchmark/*.csv` e `summary.csv` inclui as colunas `perfil`, `origem_theta` (automática ou manual) e `theta_transferido`. Assim, cada número do artigo pode ser rastreado até a configuração exata que o gerou.

---

## 10. Índice: Arboretum + pybind11

### 10.1 Tipos usados

> Os nomes abaixo seguem as versões públicas da Arboretum. Confirmar na versão fornecida pelo GBdI.

- Objeto: `stBasicArrayObject<double, int>` (vetor de `double` com um identificador `int`, que será o índice da imagem).
- Avaliador: avaliador Euclidiano que herde de `stMetricEvaluatorStatistics`, para ter `GetDistanceCount()` e `ResetStatistics()`.
- Page manager: `stMemoryPageManager` (em memória) para os experimentos de tempo; `stPlainDiskPageManager` quando se quiser medir acessos a disco.
- Árvore: `stSlimTree<tObject, tEvaluator>`.
- Consultas: `NearestQuery(obj, k)` e `RangeQuery(obj, raio)`, que retornam um `stResult` com objetos e distâncias.

### 10.2 API exposta ao Python

```python
from cbir_realce._slimtree import SlimTree

tree = SlimTree(dim=52, page_size=4096, metric="l2", storage="memory")
tree.build(vectors: np.ndarray, ids: np.ndarray)       # insere todos
ids, dists = tree.knn(query: np.ndarray, k: int)
ids, dists = tree.range(query: np.ndarray, radius: float)
tree.reset_stats()
tree.stats()   # {"distance_count": ..., "disk_reads": ..., "height": ..., "nodes": ...}
```

### 10.3 Esboço do binding

```cpp
// slimtree_bindings.cpp (esboço; ajustar aos headers da Arboretum fornecida)
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <arboretum/stSlimTree.h>
#include <arboretum/stMemoryPageManager.h>
#include <arboretum/stBasicObjects.h>
#include <arboretum/stBasicMetricEvaluators.h>

namespace py = pybind11;
using tObject    = stBasicArrayObject<double, int>;
using tEvaluator = stBasicEuclideanMetricEvaluator<tObject>;
using tTree      = stSlimTree<tObject, tEvaluator>;

class SlimTree {
public:
    SlimTree(int dim, int pageSize) : dim_(dim) {
        pm_   = new stMemoryPageManager(pageSize);
        tree_ = new tTree(pm_);
    }
    void build(py::array_t<double> X, py::array_t<int> ids) { /* laço de Add */ }
    py::tuple knn(py::array_t<double> q, int k)             { /* NearestQuery */ }
    py::tuple range(py::array_t<double> q, double r)        { /* RangeQuery */ }
    py::dict stats()                                         { /* contadores */ }
    void reset_stats()                                       { /* ResetStatistics */ }
private:
    int dim_; stMemoryPageManager* pm_; tTree* tree_;
};

PYBIND11_MODULE(_slimtree, m) {
    py::class_<SlimTree>(m, "SlimTree")
        .def(py::init<int, int>())
        .def("build", &SlimTree::build)
        .def("knn", &SlimTree::knn)
        .def("range", &SlimTree::range)
        .def("stats", &SlimTree::stats)
        .def("reset_stats", &SlimTree::reset_stats);
}
```

### 10.4 Build

- `cpp/CMakeLists.txt` compila a Arboretum como biblioteca estática e o módulo `_slimtree` com `pybind11_add_module`.
- `pyproject.toml` usa `scikit-build-core` como backend, de modo que `pip install -e .` compila o módulo.

### 10.5 Plano B

Se o binding der problema, criar um executável C++ (`slimtree_cli`) que:

1. lê vetores de um arquivo binário (`.npy` ou formato próprio);
2. constrói a árvore;
3. lê um arquivo de consultas e grava resultados e contadores em CSV.

O Python chama esse executável via `subprocess`. Menos elegante, mas desacopla as linguagens.

---

## 11. Benchmark

### 11.1 Consultas

- **k-NN:** k de 1 a 50 para as curvas; destaque para k ∈ {5, 10, 20}.
- **Range query:** raios definidos pelos percentis 1%, 5% e 10% da distribuição de distâncias entre pares do índice, calculados separadamente para cada condição. Isso permite comparar condições com escalas diferentes.

### 11.2 Métricas de eficácia (por consulta, depois agregadas por classe e macro)

- P@k = imagens relevantes entre as k primeiras ÷ k (relevante = mesma classe da consulta).
- R@k = imagens relevantes entre as k primeiras ÷ total de imagens da classe no índice.
- AP = média das precisões nas posições em que aparece uma imagem relevante (até k = 50).
- mAP = média de AP entre as consultas.
- Curva P×R: precisão interpolada em 11 níveis de revocação.

### 11.3 Métricas de custo (por consulta)

- Cálculos de distância (contador do avaliador da Arboretum).
- Acessos a disco/páginas (quando usar `stPlainDiskPageManager`).
- Tempo de consulta (média e mediana).
- Tempo de construção, altura e número de nós da árvore.
- Referência: busca sequencial (número de cálculos = tamanho do índice).

### 11.4 Saídas

- `benchmark/<condição>_<extrator>.csv`: uma linha por consulta (id, classe, k, P@k, AP, cálculos de distância, tempo).
- `benchmark/summary.csv`: médias por condição, extrator e classe.
- `figures/`: curvas P×R, boxplots de AP por condição, gráfico de cálculos de distância.

---

## 12. Modo experimento e análise estatística

### 12.1 Condições

|#|Condição|Parâmetros|
|---|---|---|
|C0|Sem realce|—|
|C1|HE|—|
|C2|CLAHE padrão|clip 2, 8×8|
|C3|CLAHE selecionado|θ* do CLAHE|
|C4|Gama padrão|γ = 0,8|
|C5|Gama selecionada|θ* da gama|

Cada condição × extrator (Haralick, LBP e, opcionalmente, histograma) gera um índice e um benchmark.

### 12.2 Testes

- AP por consulta como observação pareada (mesma consulta em todas as condições).
- Friedman entre as 6 condições; se significativo, pós-teste de Nemenyi (diagrama de diferença crítica).
- Wilcoxon pareado para as comparações principais: C3 × C2, C3 × C0, C5 × C4. Correção de Holm.
- Tamanho de efeito: r de Wilcoxon.
- O mesmo para cálculos de distância por consulta.
- Correlação entre Δρ e Δ(cálculos de distância) entre as condições.

### 12.3 Hipóteses (sem pressupor direção)

- H1: a condição de realce altera a mAP (Friedman).
- H2: os parâmetros selecionados diferem dos padrões em mAP (C3 × C2; C5 × C4).
- H3: a condição de realce altera ρ e o número de cálculos de distância na Slim-Tree.
- H4: o critério F(θ) se correlaciona com P@10 na seleção-validação (Spearman).
- H5: o efeito do realce é menor no LBP do que no Haralick.

---

## 13. Interface (Streamlit)

Navegação lateral com seis páginas, liberadas em sequência.

### 13.1 Carregar base

- Campo de texto com o caminho da pasta.
- Botão "Carregar": lista as classes, a quantidade de imagens por classe e algumas miniaturas.
- Opções: tamanho de redimensionamento, subconjunto balanceado (sim/não, imagens por classe), deduplicação (sim/não), semente.
- Mostra a divisão seleção/teste resultante.

### 13.2 Configurar métodos

- Caixas de seleção: Sem realce, HE, CLAHE, Gama.
- Extrator: Haralick, LBP, histograma.
- Critério: silhueta ou razão intra/inter; valor de λ.
- Grades de θ editáveis (pré-preenchidas com a configuração padrão).

### 13.3 Seleção de parâmetros

- Botão "Rodar seleção" com barra de progresso.
- Tabela com todas as combinações: θ, S, R, ρ, F, P@10 na validação.
- Destaque para θ* de cada realce e a correlação de Spearman do critério.
- Exemplo visual: 3 imagens de classes diferentes, original × realce padrão × realce selecionado, com histogramas.
- Botões "Confirmar seleção" e "Escolher manualmente". A escolha manual fica registrada em `theta.json` como `"origem": "manual"`.
- Botão "Salvar perfil": pede um nome e grava `profiles/<nome>/` (seção 9.6).
- Botão "Carregar perfil": lista os perfis salvos (ou recebe uma pasta), roda a verificação de compatibilidade e mostra o resultado como aviso verde, amarelo ou vermelho com as mensagens. Se o nível permitir, pula a seleção e vai direto para a confirmação, com o mesmo exemplo visual.
- Quando um perfil é carregado, a página de carga da base passa a usar a divisão do `split.csv` do perfil e desabilita a troca de semente.

### 13.4 Indexação

- Botão "Construir índice" para a condição e o extrator escolhidos.
- Mostra o tempo de construção, a altura, o número de nós e ρ.

### 13.5 Consulta

- Imagem de consulta: escolhida do conjunto de teste ou enviada pelo usuário (`st.file_uploader`).
- Tipo: k-NN (campo k) ou range (raio em percentil ou valor absoluto).
- Resultado: grade de miniaturas (imagens originais) com classe e distância; P@k da consulta; cálculos de distância.
- Opção "Ver versão realçada" para cada resultado.

### 13.6 Benchmark

- Escolha das condições e extratores; protocolo A ou B.
- Botão "Rodar benchmark" com progresso.
- Tabela de resumo, curvas P×R e boxplot de AP.
- Botão para baixar o CSV e o pacote da execução (`runs/<data>/`).

---

## 14. Testes e verificações

|Teste|O que garante|
|---|---|
|`test_enhance.py`|Saída `uint8` com o mesmo tamanho; HE produz histograma acumulado aproximadamente linear; gama com γ = 1 devolve a imagem original|
|`test_features.py`|Dimensões corretas; LBP quase igual antes e depois de uma gama (invariância monotônica)|
|`test_criteria.py`|Silhueta próxima de 1 em dados sintéticos bem separados e próxima de 0 em dados misturados; ρ calculado igual ao de uma implementação ingênua num conjunto pequeno|
|`test_metrics.py`|P@k e AP em rankings construídos à mão|
|`test_profiles.py`|Salvar e carregar um perfil devolve o mesmo θ, a mesma divisão e o mesmo scaler; vetores extraídos com o perfil carregado são idênticos aos da execução original; a verificação classifica corretamente os casos verde, amarelo e vermelho (base alterada, extrator alterado, semente alterada)|
|`test_index.py`|k-NN da Slim-Tree igual ao de uma busca sequencial em `numpy` (mesmos ids e distâncias); range idem|

O teste `test_index.py` é o mais importante: garante que a árvore devolve resultados exatos e que diferenças entre condições vêm do realce, e não de um erro no índice.

---

## 15. Cronograma

|Semana|Etapa|Entrega / critério de pronto|
|---|---|---|
|1|Ambiente e dados|`pyproject.toml`, base baixada, `dataset.py` lendo a pasta e gerando `split.csv`|
|2|Realces|`enhance.py` com Nenhum, HE, CLAHE, Gama; testes passando; figuras antes/depois|
|3|Extratores|`features.py` com Haralick, LBP, histograma; normalização; cache|
|4|Critério|`criteria.py` com silhueta, razão, ρ; testes com dados sintéticos|
|5|Seleção e perfis|`selection.py` gerando `selection_grid.csv` e `theta.json` para CLAHE e gama; `profiles.py` salvando, carregando e verificando perfis; `test_profiles.py` passando|
|6|Binding|Arboretum compilando; `_slimtree` importável no Python|
|7|Índice|`index.py` com k-NN e range; `test_index.py` passando contra busca sequencial|
|8|Benchmark|`benchmark.py` com eficácia e custo; CSV por consulta|
|9|Modo experimento|`experiment.py` rodando as 6 condições × extratores; `summary.csv`|
|10|Bases de generalização|Corel-1K: realce no canal L, histograma HSV, seleção de θ e benchmark; comparação qualitativa com o COVID|
|11|Interface I|Páginas de carga, configuração e seleção|
|12|Interface II|Páginas de indexação, consulta e benchmark|
|13|Experimentos finais|Execução na base completa; testes estatísticos; figuras|
|14|Análise|Interpretação dos resultados; verificação das hipóteses|
|15|Short paper|Texto completo no formato do evento|
|16|Apresentação|Slides e demonstração da aplicação|

Ordem de prioridade se o tempo apertar: as etapas das semanas 1–9 (pipeline, seleção, índice e benchmark pela linha de comando) são o núcleo do artigo. A interface (11–12) pode ser reduzida às páginas de consulta e benchmark.

---

## 16. Riscos e mitigação

|Risco|Efeito|Mitigação|
|---|---|---|
|Arboretum não compilar ou API diferente da esperada|Atraso no índice|Começar o binding cedo (semana 6); plano B com executável CLI; contato com o GBdI|
|Viés de fonte nos datasets de COVID|P@k alto por causa do hospital, não da doença|Declarar como limitação; experimento opcional com ROI pulmonar (máscaras do COVID-QU-Ex)|
|Quase-duplicatas entre seleção e teste|Resultados otimistas|Deduplicação com pHash antes da divisão|
|Realce não melhorar a recuperação|Resultado "negativo"|Formular hipóteses sem direção; reportar com o mesmo rigor|
|Critério F(θ) não se correlacionar com P@k|Método não se sustenta|Reportar a correlação; testar a razão intra/inter como critério alternativo|
|Tempo de extração alto (Haralick em milhares de imagens)|Experimentos lentos|Subconjunto balanceado; `joblib`; cache por θ|
|Streamlit reexecutando o script|Interface lenta|`st.session_state` e `st.cache_resource` para árvore e vetores|
|Perfil carregado com divisão diferente da original|Vazamento silencioso no benchmark|Perfil inclui o `split.csv`; verificação de compatibilidade bloqueia outra divisão na mesma base|
|Perfil reutilizado em base ou extrator diferente|Resultado atribuído ao método sem que θ tenha sido escolhido para aquele caso|Nível amarelo na verificação; coluna `theta_transferido` em todos os CSVs|

---

## 17. Extensões (fora do núcleo)

- Realce restrito à ROI pulmonar, usando as máscaras do COVID-QU-Ex.
- λ > 0 no critério, punindo o aumento de ρ.
- Terceiro realce parametrizável (unsharp masking ou top-hat morfológico).
- Busca bayesiana em vez de grade, para realces com mais parâmetros.
- Integração com a realimentação de relevância em memória do trabalho anterior.

---

## 18. Referências de partida

- MARCACINI, R. G.; OLIVEIRA, W. D.; TRAINA, A. J. M. Calibração de distância em métodos de acesso métrico por meio de realimentação de relevância. In: SIMPÓSIO BRASILEIRO DE BANCO DE DADOS (SBBD), 38., 2023. Anais [...]. p. 89–101. DOI: 10.5753/sbbd.2023.231731.
- RAHMAN, T. et al. Exploring the effect of image enhancement techniques on COVID-19 detection using chest X-ray images. Computers in Biology and Medicine, v. 132, 104319, 2021. DOI: 10.1016/j.compbiomed.2021.104319.
- TRAINA JR., C. et al. Slim-trees: high performance metric trees minimizing overlap between nodes. In: EDBT, 2000. LNCS 1777, p. 51–65.
- CHÁVEZ, E. et al. Searching in metric spaces. ACM Computing Surveys, v. 33, n. 3, p. 273–321, 2001.
- ZUIDERVELD, K. Contrast limited adaptive histogram equalization. In: HECKBERT, P. (ed.). Graphics Gems IV. Academic Press, 1994. p. 474–485.
- HARALICK, R. M.; SHANMUGAM, K.; DINSTEIN, I. Textural features for image classification. IEEE Transactions on Systems, Man, and Cybernetics, v. SMC-3, n. 6, p. 610–621, 1973.
- OJALA, T.; PIETIKÄINEN, M.; MÄENPÄÄ, T. Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. IEEE TPAMI, v. 24, n. 7, p. 971–987, 2002.
- UHER, V.; NOWAKOVÁ, J. Impact of chest X-ray images enhancement to COVID-19 classification using vector quantization and fuzzy S-tree. In: INCoS 2022. LNNS 527, p. 371–379. DOI: 10.1007/978-3-031-14627-5_38.
- WANG, J. Z.; LI, J.; WIEDERHOLD, G. SIMPLIcity: semantics-sensitive integrated matching for picture libraries. IEEE Transactions on Pattern Analysis and Machine Intelligence, v. 23, n. 9, p. 947–963, 2001.
- CARMO, J. H. V.; WATANABE, C. Realimentação de relevância em memória para consultas por similaridade em espaços métricos. In: SBBD, 2026.
