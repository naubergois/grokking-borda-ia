# Brief — pergunta, recorte, o que o paper não é

## Título de trabalho

**PT:** A terceira fase: o circuito some quando a generalização some?

**EN:** The Third Phase: Does the Fourier Circuit Die When Generalization Dies?

## Pergunta

Depois do grokking, no AdamW e num transformer enumerável (~12K parâmetros), a amplitude de Fourier do embedding cai *antes* da acurácia de teste, ou o teste cai com o circuito ainda de pé?

Limite do aprendizado, aqui, não é “cabe mais um bilhões de parâmetros”. É o ponto em que aprender a regra deixa de ser estável: o modelo já generalizou e o treino ainda empurra.

## Por que isso é borda

- Power et al. (2022): decora, platô, generaliza.
- Nanda et al. (2023): o circuito é um círculo de Fourier no embedding.
- 12K / Glimmer (arXiv:2607.05104, julho 2026): no dim-16 o círculo clássico *não* aparece; a periodicidade mora no mapa de saída. Grokking é frágil (cobertura, weight decay, até número de threads da CPU).
- Organismo enumerável (arXiv:2609.20166, agosto 2026): leis de teto e de atraso se conservam até 50M; a lei do weight decay deforma. 50M não cabe neste Mac. 12K cabe.
- Anti-grokking (arXiv:2602.02859): terceira fase, até 10⁷ passos. Diagnóstico WeightWatcher. Poucas sementes no organismo minúsculo com AdamW.
- Entropia espectral (arXiv:2604.13123): Ĥ cruza ~0,61 *antes* de generalizar. Os autores param em 5×10⁴ passos e escrevem: *se A_Fourier decai em ~10⁷ é pergunta em aberto*.
- Colapso Muon (arXiv:2608.07436): interface representação–leitura. Não é o otimizador do laptop.

Ninguém, no AdamW / 12K, alinhou no mesmo relógio: Ĥ, A_Fourier (embedding *e* mapa de saída), α do WeightWatcher, acurácia de teste.

## Máquina

Mac 16 GB. Transformer ~12K, sequência curta, AdamW, CPU ou MPS. Uma semente até 2×10⁶ passos: horas, não semanas. Trinta sementes: um fim de semana com o notebook fechado. Sem OpenRouter, sem A100.

Travar `OMP_NUM_THREADS` e `torch.set_num_threads`. No paper de 12K, só mudar o número de threads da CPU vira semente.

## Contribuição

1. Taxa da terceira fase no organismo de 12K, AdamW, vários weight decays, muitas sementes.
2. Ordem temporal pré-registrada: Ĥ, A_Fourier (saída e embedding), Correlation Trap, queda do teste.
3. Resposta à pergunta deixada em arXiv:2604.13123.
4. Corte: congelar unembed+embedding depois do grok (o que o paper Muon fez no Muon) — vale no AdamW?

## O que este paper não é

- Não é agente, residual de horizonte, setor público, ética, denúncia.
- Não é treinar LLM.
- Não é “replicar grokking”. Isso já está no livro.
- Não reivindica lei em 50M. O instrumento é o 12K.

## Hipóteses (pré-registro)

- H1: existe terceira fase em AdamW neste organismo (taxa > 0 com IC que não toca zero em pelo menos um WD).
- H2: Ĥ sobe de novo *antes* da queda do teste (a entropia que previu o grok prevê o desfazimento).
- H3: A_Fourier do *mapa de saída* cai antes ou com a queda; A_Fourier do embedding (já fraco no dim-16) não prediz.
- H4: congelar embedding e unembed no primeiro grok (teste ≥ 90%) impede a terceira fase no mesmo orçamento.

## Unidade

O run (semente × WD × se congelou). Grokking = teste ≥ 90% depois de treino ≥ 99%. Terceira fase = teste < 50% com treino ≥ 99% depois de ter grokkado.

“Não grokkou” é observação censurada (2609.20166), não zero.

## Limite honesto

Doze mil parâmetros e soma modular não são linguagem. 2×10⁶ passos podem não alcançar os 10⁷ do paper de fevereiro. Se ninguém colapsar, o paper vira taxa alta de sobrevida + os sinais no platô — ainda é resultado, se o orçamento e a regra de parada estiverem pré-registrados.
