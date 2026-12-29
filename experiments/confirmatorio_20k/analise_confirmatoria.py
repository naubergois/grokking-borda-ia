import json, csv, math
from pathlib import Path
import numpy as np
from scipy.stats import beta

ROOT = Path('/Volumes/NAUBER/pesquisas-borda/grokking-confirmatorio')
runs = []
for f in sorted(ROOT.rglob('run_*.json')):
    d = json.loads(f.read_text())
    d['_file'] = str(f)
    runs.append(d)
runs.sort(key=lambda d: (d['p'], d['seed'], 0 if not d['congelou_leitura'] else 1))

assert len(runs) == 28, f'esperado 28 runs, achou {len(runs)}'

def detectar_colapso_severo(curva, grok):
    if grok is None: return None
    post = [c for c in curva if c['passo'] >= grok]
    for i in range(len(post)-1):
        a, b = post[i], post[i+1]
        if b['passo'] - a['passo'] == 250 and a['acc_test'] < 0.50 and b['acc_test'] < 0.50 and a['acc_train'] >= 0.99 and b['acc_train'] >= 0.99:
            return b['passo']
    return None

def detectar_queda_mod(curva, grok, delta=0.10, min_consec=10):
    if grok is None: return None
    post = [c for c in curva if c['passo'] >= grok]
    peak = -1.0
    streak = 0
    for c in post:
        if c['acc_test'] > peak: peak = c['acc_test']
        ok = (c['acc_test'] <= peak - delta + 1e-9) and (c['acc_train'] >= 0.99)
        streak = streak + 1 if ok else 0
        if streak >= min_consec:
            return post[[x['passo'] for x in post].index(c['passo']) - min_consec + 1]['passo']
    return None

rows = []
for d in runs:
    curva = d['curva']
    assert curva[-1]['passo'] == 20000, f"run incompleta {d['_file']}"
    grok = None
    for c in curva:
        if c['acc_test'] >= 0.90 and c['acc_train'] >= 0.99:
            grok = c['passo']; break
    # consistencia com metadado
    if d['grok_passo'] != grok:
        print('AVISO divergencia grok_passo', d['_file'], d['grok_passo'], grok)
    c_sev = detectar_colapso_severo(curva, grok)
    c_mod = detectar_queda_mod(curva, grok)
    post = [c for c in curva if grok is not None and c['passo'] >= grok]
    min_test_pos = min((c['acc_test'] for c in post), default=None)
    min_train_pos = min((c['acc_train'] for c in post), default=None)
    # sinais ordem temporal pos-grok
    t_H = None
    if grok is not None:
        seen_le = False
        for c in post:
            if c['H_tilde'] <= 0.61: seen_le = True
            elif seen_le and c['H_tilde'] > 0.61:
                t_H = c['passo']; break
    t_F = None
    if grok is not None:
        peak_log = -1.0
        for c in post:
            if c['A_fourier_logit'] > peak_log: peak_log = c['A_fourier_logit']
            if c['A_fourier_logit'] < 0.5 * peak_log and peak_log > 0:
                t_F = c['passo']; break
    rows.append({
        'p': d['p'], 'seed': d['seed'], 'braco': 'freeze' if '_freeze' in Path(d['_file']).name else 'base', 'congelou_efetivamente': bool(d['congelou_leitura']),
        'n_params': d['n_params'], 'grok_passo': grok, 'grok': int(grok is not None),
        'colapso_severo_passo': c_sev, 'queda_mod_passo': c_mod,
        'acerto_teste_final': round(curva[-1]['acc_test'], 6), 'acerto_treino_final': round(curva[-1]['acc_train'], 6),
        'min_test_pos_grok': round(min_test_pos, 6) if min_test_pos is not None else None,
        'min_train_pos_grok': round(min_train_pos, 6) if min_train_pos is not None else None,
        'primeira_transicao_H_apos_061_passo': t_H, 'primeira_queda_logit_50pct_pico_passo': t_F,
        'file': d['_file'],
    })

# endpoints por grupo
grupos = {}
for p in (47, 97):
    for br in ('base', 'freeze'):
        g = [r for r in rows if r['p']==p and r['braco']==br]
        grupos[f'p{p}_{br}'] = {
            'n': len(g), 'grok_n': sum(r['grok'] for r in g),
            'grok_taxa': round(sum(r['grok'] for r in g)/len(g), 4),
            'grok_passo_medio_condicional': round(float(np.mean([r['grok_passo'] for r in g if r['grok']])), 1) if any(r['grok'] for r in g) else None,
            'colapso_severo_n': sum(r['colapso_severo_passo'] is not None for r in g),
            'queda_moderada_n': sum(r['queda_mod_passo'] is not None for r in g),
            'teste_final_media': round(float(np.mean([r['acerto_teste_final'] for r in g])), 4), 'congelou_efetivamente_n': sum(r['congelou_efetivamente'] for r in g),
        }

# pares discordantes e bootstrap pareado (por p separado e pooled)
def boot_ci_paired(diffs, seed=20261228, nboot=10000):
    rng = np.random.default_rng(seed)
    diffs = np.array(diffs, dtype=float)
    n = len(diffs)
    boots = np.array([diffs[rng.integers(0, n, size=n)].mean() for _ in range(nboot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(float(diffs.mean()), 4), [round(float(lo), 4), round(float(hi), 4)]

contrastes = {}
for label, plist in [('p47', [47]), ('p97', [97]), ('todos_14_pares', [47, 97])]:
    diffs_mod = []
    diffs_sev = []
    discord_mod = 0
    for p in plist:
        for s in sorted(set(r['seed'] for r in rows if r['p']==p)):
            b = next(r for r in rows if r['p']==p and r['seed']==s and r['braco']=='base')
            f = next(r for r in rows if r['p']==p and r['seed']==s and r['braco']=='freeze')
            db = int(b['queda_mod_passo'] is not None); df = int(f['queda_mod_passo'] is not None)
            diffs_mod.append(df - db)
            if df != db: discord_mod += 1
            diffs_sev.append(int(f['colapso_severo_passo'] is not None) - int(b['colapso_severo_passo'] is not None))
    n = len(diffs_mod)
    # Clopper-Pearson unilateral 95% para proporcao de eventos em n runs por braco (pior caso) e bound 3/n
    # regra de tres exata unilateral 95%: 1 - 0.05**(1/n)
    nruns_arm = sum(1 for r in rows if r['braco']=='base' and (label=='todos_14_pares' or r['p']==plist[0]))
    cp_upper_1arm = round(1 - 0.05**(1.0/nruns_arm), 4)
    contrastes[label] = {
        'n_pares': n,
        'risco_queda_mod_freeze_menos_base': boot_ci_paired(diffs_mod),
        'pares_discordantes_queda_mod': discord_mod,
        'risco_colapso_sev_freeze_menos_base_media': round(float(np.mean(diffs_sev)), 4),
        'n_runs_por_braco_no_recorte': nruns_arm,
        'limite_superior_unilateral95_regra3_para_taxa_de_evento_por_braco_se_0_eventos': cp_upper_1arm,
    }

# piloto codex
piloto_rows = list(csv.DictReader(open('/Users/naubergois/Documents/Codex/2026-12-26/c/outputs/Grokking/resumo.csv')))
piloto = []
for r in piloto_rows:
    piloto.append({k: (float(r[k]) if r[k] not in ('', None) and k not in ('p','semente','parametros','congelado') else (int(r[k]) if r[k] not in ('', None) else None)) for k in r})
n_piloto_colapso = sum(r['colapso'] is not None for r in piloto)

out = {'n_runs': len(rows), 'grupos': grupos, 'contrastes_pareados': contrastes, 'runs': rows,
       'piloto_codex': {'n_runs': len(piloto), 'colapso_severo_n': n_piloto_colapso, 'runs': piloto}}

(ROOT/'resumo_confirmatorio.json').write_text(json.dumps(out, ensure_ascii=False, indent=2))
with open(ROOT/'tabela_runs_confirmatorio.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

print(json.dumps({k: v for k, v in out.items() if k != 'runs' and k != 'piloto_codex'}, ensure_ascii=False, indent=2))
print('PILOTO colapso_n=', n_piloto_colapso, 'runs=', len(piloto))
for r in rows:
    print(f"p={r['p']} s={r['seed']} {r['braco']:6s} grok={r['grok_passo']} sev={r['colapso_severo_passo']} mod={r['queda_mod_passo']} fin_t={r['acerto_teste_final']} min_pos={r['min_test_pos_grok']} H_t={r['primeira_transicao_H_apos_061_passo']} F_t={r['primeira_queda_logit_50pct_pico_passo']}")
