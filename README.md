<p align="center"><img src="assets/logo.png" alt="SlimLens" width="420"></p>

# SlimLens

Recuperação de imagens por conteúdo (CBIR) com **seleção automática dos parâmetros de realce** e indexação numa **Slim-Tree** (biblioteca Arboretum, GBdI/ICMC-USP).

Projeto final de Processamento de Imagens (UNIR, 2026), por João Henrique Vieira do Carmo. O plano completo está em [SlimLens - Projeto de PDI.md](SlimLens%20-%20Projeto%20de%20PDI.md).

## Como funciona

```
dataset ──► enhance ──► features ──► selection ──► benchmark ──► stats
(pasta,     (HE,        (Haralick,   (silhueta,    (P@k, mAP,    (Friedman,
 pHash,      CLAHE,      LBP,         ρ, F(θ),      P×R, custo)   Wilcoxon,
 divisão)    gama)       histogramas) Spearman)        │          Nemenyi)
                                                       ▼
                                   index.py ──pybind11──► _slimtree (C++, Arboretum)
```

1. A base é dividida em seleção-treino, seleção-validação e teste, estratificada por classe. Quase-duplicatas (pHash, Hamming ≤ 2) ficam sempre do mesmo lado da divisão.
2. Para cada realce parametrizável (CLAHE e gama, 12 combinações cada), θ\* = argmax F(θ), com F(θ) = S(θ) − λ·max(0, ρ(θ) − ρ0). Tudo é calculado só na seleção-treino. O critério é validado pela correlação de Spearman entre F(θ) e o P@10 na seleção-validação.
3. Cada condição (C0 sem realce, C1 HE, C2/C3 CLAHE padrão/selecionado, C4/C5 gama padrão/selecionada) × extrator gera uma Slim-Tree, e as consultas do teste medem eficácia (P@k, R@k, AP, mAP, P×R) e custo (cálculos de distância, leituras de página, tempo).
4. A estatística usa AP por consulta como observação pareada: Friedman e Nemenyi, Wilcoxon (C3×C2, C3×C0, C5×C4) com correção de Holm e tamanho de efeito r, Spearman entre Δρ e Δcusto, e H5 (Haralick × LBP).

O teste nunca participa da escolha de θ nem do ajuste do z-score.

## Instalação

Requisitos: Python 3.11 ou 3.12, CMake ≥ 3.20, g++ com C++17 e **os headers de desenvolvimento do Python**:

```bash
sudo apt install python3.12-dev cmake g++     # Ubuntu/Debian
```

A Arboretum é um submódulo git (`arboretum/`, de https://bitbucket.org/gbdi/arboretum.git). Clone com os submódulos, ou baixe-os depois:

```bash
git clone --recurse-submodules <url-do-slimlens>
git submodule update --init      # se já clonou sem --recurse-submodules
```

Depois, na raiz do projeto:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"        # compila a Arboretum e o módulo _slimtree
pytest                          # 58 testes; test_index.py confere a árvore contra a busca sequencial; test_gui.py percorre a interface (pulado sem display)
```

A Arboretum é lida de `arboretum/` (outra pasta: `pip install -e . -Ccmake.define.ARBORETUM_DIR=/caminho`). Depois de mudar algo no C++ ou trocar os headers do Python, apague `build/` e reinstale.

## Uso

### Interface

```bash
slimlens app                  # ou: python -m slimlens.gui
slimlens app --pasta ~/exp    # pasta de trabalho (profiles/, runs/, cache/); padrão: pasta atual
```

A interface é em Tkinter (se faltar, `sudo apt install python3-tk`). São seis abas; as de etapas ainda não liberadas ficam bloqueadas até a etapa anterior ser concluída. Os processos longos (carregar base, seleção, indexação, consulta, benchmark) rodam em segundo plano: dá para trocar de aba sem interrompê-los, e a barra no rodapé mostra o que está rodando, o progresso e o tempo. Enquanto um processo roda, os botões que iniciariam outro ficam desativados. Pastas e arquivos são escolhidos pelo seletor do sistema (botões “Escolher pasta…” e “Escolher arquivo…”).

Abas:

1. **Carregar base**: pasta da base (uma subpasta por classe), tamanho, subconjunto balanceado, deduplicação, semente e frações. Mostra as classes, a divisão e miniaturas.
2. **Configurar métodos**: realces, extratores, critério (silhueta ou 1 − razão intra/inter), λ, distância (L2/L1) e grades de θ. Em bases coloridas, aparece a opção de realce na luminância.
3. **Seleção de parâmetros**: roda a busca na grade e mostra a tabela (θ, S, R, ρ, F, P@10), θ\* com o Spearman do critério, o gráfico F × P@10 e o exemplo visual (original × padrão × selecionado, com histogramas). Aqui também se confirma θ, se escolhe θ manualmente e se salvam e carregam perfis.
4. **Indexação**: constrói a Slim-Tree de uma condição × extrator, no protocolo A ou B, com páginas em memória ou em disco. Mostra o tempo de construção, a altura, o número de nós e ρ.
5. **Consulta**: k-NN ou range (raio em percentil ou absoluto), com imagem do teste ou enviada pelo usuário. Mostra os resultados com a classe e a distância, o P@k, os cálculos de distância e as leituras de página, e a opção de ver a versão realçada.
6. **Benchmark**: condições × extratores × protocolos. Mostra o resumo, as curvas P×R e P@k, os boxplots de AP, o custo e a estatística, e permite exportar o CSV e o `.zip` da execução ou abrir a pasta dela.

### Linha de comando

```bash
# só a seleção de θ (e salvar um perfil por extrator)
slimlens selecao --base /dados/covid19_radiography --extratores haralick lbp --perfil covid_s42

# experimento completo: seleção + C0..C5 × extratores + estatística + figuras
slimlens experimento --base /dados/covid19_radiography --protocolos A B

# base inteira (sem subconjunto balanceado), reaproveitando θ e a divisão de um perfil
slimlens experimento --base /dados/covid19_radiography --por-classe 0 \
    --perfil-carregar profiles/covid_s42_haralick
```

## Saídas

Cada execução gera uma pasta `runs/<data>/` com:

| Arquivo | Conteúdo |
|---|---|
| `config.json`, `split.csv` | configuração, informações da base e divisão usada |
| `selection_grid.csv`, `theta.json`, `criterio_spearman.csv` | toda a grade de θ, os θ\* e a validação do critério (H4) |
| `benchmark/<cond>_<extrator>[_B].csv` | uma linha por consulta: AP, P@k, R@k, cálculos de distância, leituras de página, tempo, `exato` |
| `benchmark/range_*.csv`, `range_summary.csv` | range queries nos percentis 1, 5 e 10 % das distâncias entre pares |
| `benchmark/summary.csv` | médias macro e por classe, ρ do índice, altura, nós, custo da busca sequencial |
| `benchmark/stats_*.csv` | Friedman, Nemenyi, ranks médios, Wilcoxon (Holm, r), Spearman Δρ × Δcusto, H5 |
| `features/*.npz` | vetores normalizados do índice e das consultas, com o scaler |
| `figures/*.png` | P×R, P@k, boxplot de AP, custo, diferença crítica, F × P@10 |

Todos os CSVs de benchmark têm as colunas `perfil`, `origem_theta` (padrao/automatica/manual) e `theta_transferido`, para que cada número possa ser rastreado até a configuração que o gerou.

## Perfis de parâmetros

`profiles/<nome>/` guarda `profile.json` (θ e o contexto da escolha), `split.csv` e `scaler_<extrator>_<realce>.npz`. Ao carregar um perfil, a verificação de compatibilidade devolve:

- **verde**: mesma base, mesmo extrator e mesmo pré-processamento. Carrega θ, a divisão e o scaler.
- **amarelo**: outra base ou outro extrator/pré-processamento. Pode ser usado, mas o benchmark é marcado com `theta_transferido = true`.
- **vermelho**: divisão diferente na mesma base (vazamento), versão desconhecida ou arquivos faltando. O perfil não é usado.

Na mesma base, a divisão é sempre a do `split.csv` do perfil, e a interface trava a semente.

## Estrutura

```
config/default.json        grades de θ, extratores, k, λ, sementes
src/slimlens/
  dataset.py               leitura, subconjunto, pHash, divisão estratificada por grupos
  enhance.py               Nenhum, HE, CLAHE, Gama (interface comum; realce na luminância para cor)
  features.py              Haralick (52), LBP nri_uniform (59), histograma (64), HSV (128); z-score
  cache.py, pipeline.py    cache de vetores por (realce, θ, extrator, lista) e Workspace paralelo
  criteria.py              silhueta, razão intra/inter, ρ, F(θ)
  selection.py             busca na grade e validação do critério
  profiles.py              salvar, carregar e verificar perfis
  index.py                 wrapper da Slim-Tree e busca sequencial de referência
  retrieval_metrics.py     P@k, R@k, AP, P×R interpolada
  benchmark.py             índice por condição, protocolos A e B, k-NN e range
  experiment.py, stats.py  modo experimento e testes estatísticos
  plots.py, cli.py          figuras, linha de comando
  gui/                     interface Tkinter (uma aba por etapa, tarefas em thread, barra de status)
cpp/slimtree_bindings.cpp  módulo pybind11 sobre a Arboretum
arboretum/                 código da Arboretum (GBdI/ICMC-USP)
tests/                     pytest
```

## Notas de implementação

- **Page manager em memória.** Nesta versão da Arboretum, alguns trechos da `stSlimTree` (por exemplo, a criação da raiz em `Add`) fazem `delete` na página em vez de chamar `ReleasePage`. Isso funciona com o `stPlainDiskPageManager`, que entrega cópias, mas corrompe o `stMemoryPageManager`. O binding usa um page manager em memória próprio, com a mesma semântica de cópia do de disco. Assim o código da Arboretum fica intocado, e as leituras de página são contadas igualmente nos dois modos.
- **Exatidão.** Em todo benchmark, a coluna `exato` confere, consulta a consulta, se as k distâncias devolvidas pela Slim-Tree são as mesmas da busca sequencial. A curva P×R usa o ranking completo da busca sequencial, que é exato e equivalente ao da árvore.
- **Distância.** O binding usa um avaliador próprio, L2 ou L1, com contador de 64 bits. Os avaliadores do diretório `hermes/` da Arboretum usam especificações dinâmicas de exceção (`throw(...)`), que foram removidas no C++17.
- **Tamanho de página.** O padrão é `auto`: 4096 bytes, ou a menor potência de 2 em que caibam 6 objetos por nó (8192 para o HSV de 128 dimensões). O tamanho usado aparece no resumo.
