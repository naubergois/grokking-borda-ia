# Protocolo — terceira fase no Mac

Pré-registrar no OSF: arquitetura, WD, seeds, regra de grok, regra de colapso, orçamento de passos, quais sinais, critério de ordem. Threads da CPU entram no registro.

## Modelo (cabe em 16 GB)

Transformer estilo Llama, ~12K parâmetros, hidden 16, 2 camadas, 4 cabeças — o organismo de arXiv:2607.05104. Ou o 2-camadas atenção+MLP do Nanda, se o 12K não estiver com código aberto: declara a escolha *antes* do primeiro run.

Tarefa: (a + b) mod p, p ∈ {47, 97}. Grade completa. Fração de treino 0,3 (acima da cobertura que o paper de 12K mediu; se 0,3 não grokkar, sobe para o limiar publicado e registra).

Otimizador: AdamW. Learning rate fixo (o do paper 12K). Batch = domínio de treino (full-batch, se couber).

## Fatores

| Fator | Níveis |
|---|---|
| Weight decay | 0, 0,1, 1,0 |
| Seed | 30 valores pré-listados |
| Congela depois do grok | não / sim (embedding + unembed) |

Célula cara: WD × seed no braço sem congelar (90 runs). Braço congelar: só nas sementes que grokaram, a partir do checkpoint do primeiro grok (pareado).

Orçamento: 2×10⁶ passos ou colapso, o que vier primeiro. Se o MPS estiver rápido, sobe o teto no registro *antes* de olhar o teste.

## Sinais (a cada 250 passos)

- Acurácia treino e teste (domínio inteiro; é o ponto do organismo enumerável).
- Ĥ: entropia espectral normalizada da covariância da representação (2604.13123).
- A_Fourier no embedding e no mapa de logits (DFT nas frequências 1…⌊p/2⌋; concentrações e pico).
- Norma L2 dos pesos.
- Opcional, mais lento: WeightWatcher α e Correlation Trap nas matrizes lineares (2602.02859). Se o tempo apertar, só nos checkpoints de grok, +10k, +100k, fim.

## Regras

- Grok: teste ≥ 0,90 e treino ≥ 0,99.
- Terceira fase: depois de grok, teste < 0,50 com treino ≥ 0,99 em duas avaliações seguidas.
- Censura: chegou no teto sem cair → sobrevida, não “não existe terceira fase”.
- Ordem (H2, H3): o sinal “vira” no primeiro passo em que cruza o limiar pré-registrado (Ĥ sobe de volta acima de 0,61; A_Fourier do logit cai abaixo de 50% do pico pós-grok). Comparar esses tempos com o tempo da queda do teste. Bootstrap nas sementes.

## Controle numérico

```
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

`torch.set_num_threads(1)` no runner. Mesmo binário, mesmo device (CPU *ou* MPS, não misturar no mesmo fator). O paper de 12K perdeu sementes só com a ordem da redução.

## O que não fazer

- Não treinar 1M nem 50M neste Mac.
- Não trocar de otimizador no meio (Muon é outro paper).
- Não chamar platô de terceira fase.
- Não afirmar círculo de Fourier no embedding se o 12K já mostrou que ele não está lá — o sinal primário é o mapa de saída.

## Cronograma

| Semana | Entrega |
|---|---|
| 1 | Runner 12K + soma modular + log dos sinais + 2 seeds de fumaça |
| 2 | 90 runs sem congelar (WD × seed) |
| 3 | Braço congelar pareado + bootstrap da ordem |
| 4 | Tabelas, curvas, draft |

Se a semana 1 não reproduzir grokking em pelo menos uma semente, o resto não começa.

---

## Emenda registrada em 28/12/2026 — coorte confirmatória de 20.000 passos (preserva o protocolo original acima)

O protocolo original de 90 runs ($\lambda \in \{0, 0{,}1, 1{,}0\}$ × 30 seeds) até $2\times 10^6$ passos e pré-registro externo OSF **permanece como protocolo completo planejado e NÃO foi integralmente executado**. O que foi executado em 28/12/2026 foi uma **coorte confirmatória parcial de horizonte**, pré-registrada **localmente** (documento datado `PREREGISTRO.md` com SHA-256 do runner, não OSF) **antes** de iniciar as sementes novas 101+:

1. **Tamanho exato corrigido:** TinyLlamaModular(d_model=16, n_layers=2, n_heads=4, d_ff=48) tem **8.304 parâmetros para p=47** e **9.904 para p=97**. O rótulo "~12K" neste protocolo é arredondamento histórico do paper de referência, não contagem exata deste organismo.
2. **Escopo da coorte executada:** $\lambda = 1{,}0$ fixo; pares `base` × `freeze` nas sementes 101–108 (p=47, 8 sementes) e 101–106 (p=97, 6 sementes), total **28 execuções** de **20.000 passos** (horizonte = 1% do teto de 2M), CPU single-thread, full-batch AdamW (lr=1e-3, betas=(0.9,0.98), wd=1.0), treino 0,30, avaliação do domínio completo a cada 250 passos.
3. **Intervenção `freeze`:** congela `tok_emb` + `unembed` **na primeira avaliação** em que teste ≥ 0,90 e treino ≥ 0,99, preservando momentos e contadores do AdamW (variante `piloto_pareado.py` do Codex adaptada por Kimi apenas removendo o `break` de colapso para atingir 20.000 passos). Runs `freeze` que não atingem grok não congelam pesos e são analisadas no braço `freeze` por intenção de tratamento.
4. **Endpoints acrescentados antes da coleta:** além do colapso severo original (teste <0,50 com treino ≥0,99 em 2 avaliações seguidas), queda moderada sustentada (teste ≤ máximo corrente pós-grok − 0,10 por ≥10 avaliações consecutivas com treino ≥0,99), contraste pareado `freeze − base` com bootstrap 10.000 nas sementes (seed 20261228), e regra explícita: com 0 eventos, reportar limite superior unilateral 95% e censura à direita em 20.000 passos, **sem anunciar terceira fase nem estabilidade universal**. Ordem temporal (Ĥ e A_Fourier_logit) calculada **somente** em runs com evento pré-registrado, sem imputação.
5. **Resultado resumido:** 0 colapsos severos e 0 quedas moderadas sustentadas nas 28 runs; efeito de o congelamento imediato limitar a consolidação do acerto final documentado em `paper/main.tex`. Projeção de custo medida para 2M passos em 1 núcleo CPU: ~2,38 h/run (p=47) e ~9,04 h/run (p=97) — expansão de orçamento depende de decisão explícita do Nauber.
