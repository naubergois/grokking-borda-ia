# Estado — atualizado em 28 de dezembro de 2026

Recorte: o limite do aprendizado num modelo enumerável que o Mac roda — a terceira fase do grokking (anti-grokking em transformer de 8.304 ou 9.904 parâmetros, historicamente chamado de "~12K", com AdamW).

## Feito (até 26 de dezembro de 2026)

- Tema, protocolo (PROTOCOLO.md), brief (BRIEF.md), venues (VENUES.md) e schema (experiments/schema-run.json) definidos.
- Implementados `experiments/run_third_phase.py` (TinyLlamaModular, AdamW, threads=1, log dos sinais, braço `--freeze-post-grok`) e `experiments/analyze_order.py`, com smoke test validado (500 passos em 2,29 s).

## Feito em 28 de dezembro de 2026 (coorte confirmatória 20 mil passos)

- Piloto de referência (Codex, sementes 42/43, 6 runs, 20k passos): 0 colapsos severos; p=47 s42 base 0,9858 vs freeze 0,8241 no teste final (pico freeze 0,9114 vs base 0,9942); p=47 s43 base não generalizou (0,3001); p=97 runs grokked 0,9988–1,0000.
- **Pré-registro local datado antes das sementes novas** em `/Volumes/NAUBER/pesquisas-borda/grokking-confirmatorio/PREREGISTRO.md` (SHA-256 do runner `f1525c9a0c3cd5ffc3598a3893c8de8bddb07e70625dcb9245713d825fefabed`). Não é pré-registro externo em OSF.
- **28 execuções completas de 20.000 passos** (14 pares base/freeze: p=47 seeds 101–108; p=97 seeds 101–106; wd=1,0, lr=1e-3, treino 0,30, CPU 1 thread). Resultados e código de análise copiados para `experiments/confirmatorio_20k/` e manuscrito reescrito em `paper/main.tex` (PDF de 5 páginas compilado em `paper/main.pdf`).
- **Resultados primários:** pareamento exato até o grok (passos de grok idênticos nos pares que generalizaram). Grok: 7/8 (87,5%) por braço em p=47 e 6/6 (100%) por braço em p=97. **0 colapsos severos** (teste <0,50 com treino ≥0,99 por 2 avaliações) e **0 quedas moderadas sustentadas** (queda ≥0,10 do pico corrente por ≥10 avaliações seguidas com treino ≥0,99). Contraste pareado freeze−base do risco de queda sustentada = 0,0 [IC95 0,0; 0,0], 0 pares discordantes. Limite superior unilateral 95% para evento por braço com 0/14 = **19,26%** (31,23% em n=8; 39,30% em n=6). Ordem temporal sem amostra de eventos (não imputada).
- **Efeito do congelamento sobre consolidação (secundário):** congelar embedding+unembed no 1º grok **impede a consolidação completa**: acerto final condicional ao grok = **0,8498 (freeze) vs 0,9901 (base)** em p=47 e **0,9386 vs 1,0000** em p=97. Em 1 run (p=97 s105 freeze) houve queda abrupta apenas na última avaliação (passo 20.000: treino 0,7070, teste 0,6599) com `A_fourier_logit=0,999` — reportada no manuscrito apenas como observação terminal censurada exploratória, fora dos endpoints.
- **Correção de parâmetros:** 8.304 (p=47) e 9.904 (p=97), não 12K (12K era rótulo arredondado antigo). Corrigido no manuscrito, título, ficha da ponte e emenda do `PROTOCOLO.md`.

## Bloqueio / Próximos passos (dependem do Nauber e coautores)

1. **Decidir se ampliam o horizonte/orçamento além de 20k passos:** extrapolação linear medida para 2.000.000 passos em 1 thread CPU dá ~2,38 h/run (p=47) e ~9,04 h/run (p=97), ou seja ~514 horas de núcleo único (~21,4 dias) só para as 90 runs base, e ~40–43 dias com braços freeze. Inviável no Mac atual sem recurso dedicado ou nova definição de orçamento pré-registrada.
2. **Pré-registro externo em OSF:** não feito (exige login/aprovação do Nauber); por enquanto existe pré-registro local datado com hash SHA-256.
3. Revisão humana do manuscrito por coautores antes de submissão a qualquer venue (não há push nem envio externo realizado).
