# Pré-registro da coorte confirmatória — Grokking (28/12/2026, 14:46:24 -03)

Registrado ANTES de iniciar qualquer execução com as sementes 101–108 (p=47) e 101–106 (p=97).
Estas sementes nunca foram usadas no piloto (que usou apenas sementes 42 e 43). Não é pré-registro externo em OSF (que depende de aprovação/login do Nauber); é pré-registro local datado com hash SHA-256 do código congelado.

- Runner: `runner_pareado.py`, SHA-256 `f1525c9a0c3cd5ffc3598a3893c8de8bddb07e70625dcb9245713d825fefabed`
- Origem: variante `piloto_pareado.py` de Codex (preserva momentos e contadores do AdamW ao congelar; gradients None; assert de igualdade dos pesos congelados até o fim), com UMA alteração declarada: removido o `break` ao detectar colapso, para que todas as execuções alcancem o horizonte completo de 20.000 passos e permitam medir quedas moderadas sustentadas e recuperação.
- Parâmetros exatos do modelo TinyLlamaModular(d_model=16, n_layers=2, n_heads=4, d_ff=48): **8.304 parâmetros para p=47** e **9.904 para p=97**. O rótulo "12K" era aproximação histórica e não será usado como contagem exata.
- Tarefa: (a+b) mod p, fração de treino 0,30 (divisão sorteada por seed), domínio completo p² avaliado a cada 250 passos.
- Otimizador: AdamW(lr=1e-3, betas=(0.9,0.98), wd=1.0), full-batch, CPU, threads=1 (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `torch.set_num_threads(1)`), device CPU fixo.

## Coorte e braços
- p=47: seeds 101..108 (8 sementes) × braços base e freeze → 16 execuções.
- p=97: seeds 101..106 (6 sementes) × braços base e freeze → 12 execuções.
- Total: 28 execuções. Pareamento exato por (p, seed): mesma inicialização e mesmo conjunto de treino; divergência apenas a partir da primeira avaliação de grok.
- Intervenção freeze: congela `tok_emb` + `unembed` no primeiro passo em que acc_test ≥ 0,90 e acc_train ≥ 0,99.

## Endpoints pré-registrados
1. Taxa de generalização (grok) por módulo e braço (grokked = true; separar "ausência de generalização em 20 mil passos" de "colapso posterior").
2. Colapso severo (regra primária original): pós-grok, acc_test < 0,50 com acc_train ≥ 0,99 em duas avaliações seguidas (500 passos).
3. Queda moderada sustentada (secundária, definida para detectar degradação parcial sem colapso a 50%): após grok, acc_test ≤ máximo corrente pós-grok de acc_test − 0,10 por ≥10 avaliações consecutivas (2.500 passos), com acc_train ≥ 0,99 em todas elas.
4. Contraste pareado primário: risco de queda moderada sustentada (freeze − base) por (p, seed), com pares discordantes e bootstrap 95% nas sementes (10.000 reamostragens, seed 20261228). Se 0 eventos: reportar limite superior exato de Clopper-Pearson (ou bound de regra de três) e NÃO anunciar terceira fase nem proteção.
5. Ordem temporal dos sinais (secundária, só entre runs com evento; nunca imputar): primeira transição estrita pós-grok de Ĥ de ≤0,61 para >0,61; primeira queda de A_fourier_logit abaixo de 50% do pico corrente pós-grok; comparar com passo do evento de acurácia.

Decisão editorial: sem eventos de colapso na coorte, o manuscrito reporta ausência de evidência de terceira fase no horizonte de 20 mil passos (censura à direita em 1% do teto de 2M do protocolo original), não confirmação de estabilidade infinita.
