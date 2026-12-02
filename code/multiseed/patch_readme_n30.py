#!/usr/bin/env python3
"""Patch docs/README.md multi-seed blocks from results/multiseed_30/summary.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / 'results' / 'multiseed_30' / 'summary.json'
README = ROOT / 'docs' / 'README.md'


def main():
    s = json.load(SUMMARY.open())

    def D(rid, key, digits=None):
        b = s['runs'][rid]['metrics'][key]
        mean, std = b['mean'], b['std']
        if digits is None:
            digits = 2 if key in ('knn_acc', 'p_knn_acc', 's_knn_acc') else 4
        return f'{mean:.{digits}f} ± {std:.{digits}f}'.replace('-', '−')

    def detail_table(rid, include_p=True):
        lines = [
            '| | nmi | ari | f_score | acc | knn |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
            (
                f'| concat(P,S) | {D(rid, "nmi")} | {D(rid, "ari")} | '
                f'{D(rid, "f_score")} | {D(rid, "acc")} | {D(rid, "knn_acc")} |'
            ),
        ]
        if include_p:
            lines.append(
                f'| concat(P) | {D(rid, "p_nmi")} | {D(rid, "p_ari")} | — | '
                f'{D(rid, "p_acc")} | {D(rid, "p_knn_acc")} |'
            )
        lines.append(
            f'| mean(S) | {D(rid, "s_nmi")} | {D(rid, "s_ari")} | — | '
            f'{D(rid, "s_acc")} | {D(rid, "s_knn_acc")} |'
        )
        return '\n'.join(lines)

    def probes(rid, bold_delta=False, bold_cka=False, own_label='Own-view recon'):
        delta = D(rid, 'probe_XA_S_minus_P_r2')
        cka = D(rid, 'align_cka_mean')
        if bold_delta:
            delta = f'**{delta}**'
        if bold_cka:
            cka = f'**{cka}**'
        return (
            f'Probes: subtype←S_other = {D(rid, "probe_subtype_from_S_other_acc")} | '
            f'X←S R² = {D(rid, "probe_XA_from_S_other_r2")} | '
            f'X←P R² = {D(rid, "probe_XA_from_P_other_r2")} | '
            f'Δ(S−P) = {delta}  \n'
            f'{own_label}: X←S = {D(rid, "probe_Xm_from_S_own_r2")} | '
            f'X←P = {D(rid, "probe_Xm_from_P_own_r2")} | '
            f'X←[P;S] = {D(rid, "probe_Xm_from_PS_own_r2")}  \n'
            f'Alignment: cosine = {D(rid, "align_cosine_mean")} | '
            f'CCA = {D(rid, "align_cca_mean")} | CKA = {cka}'
        )

    def row_compact(label, rid, bold_delta=False, bold_cka=False):
        delta = D(rid, 'probe_XA_S_minus_P_r2')
        cka = D(rid, 'align_cka_mean')
        if bold_delta:
            delta = f'**{delta}**'
        if bold_cka:
            cka = f'**{cka}**'
        return (
            f'| {label} | {D(rid, "s_nmi")} | {D(rid, "p_nmi")} | {D(rid, "nmi")} | '
            f'{D(rid, "gap_S_minus_PS")} | {delta} | '
            f'{D(rid, "probe_Xm_from_S_own_r2")} | {D(rid, "probe_Xm_from_P_own_r2")} | '
            f'{D(rid, "probe_Xm_from_PS_own_r2")} | {cka} |'
        )

    text = README.read_text()

    text = text.replace(
        '**Multi-seed (headline tables):** MOCSS, Method 1, Method 1 VICReg, Method 2 (incl. high-NMI), Method 3 (incl. high-NMI), Method 4, Method 2 + OMIDIENT private, and both OMIDIENT rows report **mean ± sample std** over training seeds `{21, 22, 23, 24, 25}` (n=5). Data splits stay fixed (`random_state=1`). Source: `results/multiseed/summary.json` (`run_multiseed.slurm` / `run_multiseed_m34.slurm`). Top-10 leaderboards and the without-`b_m` appendix remain **single-seed** (seed 21) unless noted.',
        '**Multi-seed (headline tables):** MOCSS, Method 1, Method 1 VICReg, Method 2 (incl. high-NMI), Method 3 (incl. high-NMI), Method 4, Method 2 + OMIDIENT private, and both OMIDIENT rows report **mean ± sample std** over training seeds `{21…50}` (n=30). Data splits stay fixed (`random_state=1`). Source: `results/multiseed_30/summary.json` (`run_multiseed_30.slurm`). The older 5-seed aggregate remains at `results/multiseed/`. Top-10 leaderboards and the without-`b_m` appendix remain **single-seed** (seed 21) unless noted.',
    )
    text = text.replace(
        'All rows below are mean ± std over 5 training seeds.',
        'All rows below are mean ± std over 30 training seeds (`{21…50}`).',
    )

    compact = '\n'.join(
        [
            '| Config | mean(S) NMI | concat(P) NMI | concat(P,S) NMI | gap S−PS | Δ X R² | X←S own | X←P own | X←[P;S] own | CKA |',
            '| ------ | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
            row_compact('MOCSS', 'mocss'),
            row_compact('M1 + `b_m` loss-best (a1.5 b0.7 g0.7 p0.5)', 'method1'),
            row_compact('VICReg + `b_m` loss-best (a0.7 b0.5 v0.1 p1.0)', 'method1_vicreg'),
            row_compact('M2 loss-best', 'method2'),
            row_compact('M2 high-NMI (r0.5 c0.5 v0.1)', 'method2_high_nmi'),
            row_compact('M3 spectral loss-best (s2 r1 c0)', 'method3', bold_delta=True),
            row_compact('M3 high-NMI (s1.0 r0.5 c0)', 'method3_high_nmi'),
            row_compact('M4 invariant loss-best', 'method4', bold_delta=True, bold_cka=True),
        ]
    )
    text, n = re.subn(
        r'\| Config \| mean\(S\) NMI \|.*?\n(?:\|(?! ---).*?\n)+',
        compact + '\n',
        text,
        count=1,
        flags=re.S,
    )
    assert n == 1, n

    def sum_row(name, cfg, rid, has_loss=True):
        loss = '—' if not has_loss else D(rid, 'eval_loss')
        return (
            f'| {name} | `{cfg}` | {D(rid, "nmi")} | {D(rid, "s_nmi")} | {D(rid, "ari")} | '
            f'{D(rid, "acc")} | {D(rid, "knn_acc")} | {loss} |'
        )

    summary = '\n'.join(
        [
            '| Method | Best config | concat NMI | s_nmi | ARI | Acc | kNN | eval_loss |',
            '| ------ | ----------- | ---: | ---: | ---: | ---: | ---: | ---: |',
            sum_row('MOCSS (AE)', '0.0004_0.0007', 'mocss', False),
            sum_row('Method 1 (+`b_m`)', '0.0004_0.0007_a1.5_b0.7_g0.7_p0.5_l1.0', 'method1'),
            sum_row(
                'Method 1 VICReg (+`b_m`)',
                '0.0004_0.0007_a0.7_b0.5_v0.1_p1.0_l1.0',
                'method1_vicreg',
            ),
            sum_row('Method 2', '0.0004_0.0007_r1.5_c0.5_v0.1', 'method2'),
            sum_row(
                'Method 3 (spectral)',
                '0.0004_0.0007_s2.0_r1.0_c0.0_v0.1_vw0.5_lk0.5',
                'method3',
            ),
            sum_row(
                'Method 4 (invariant)',
                '0.0004_0.0007_d0.5_a2.0_r1.0_vw0.5_lk0.5_c0.5_v0.1',
                'method4',
            ),
        ]
    )
    text, n = re.subn(
        r'\| Method \| Best config \| concat NMI \| s_nmi \| ARI \| Acc \| kNN \| eval_loss \|\n'
        r'\| ------ \| ----------- \| ---: \| ---: \| ---: \| ---: \| ---: \| ---: \|\n'
        r'(?:\|(?! ---).*?\n)+',
        summary + '\n',
        text,
        count=1,
    )
    assert n == 1, n

    text = text.replace('seeds `{21…25}`', 'seeds `{21…50}`')
    text = text.replace('(n=5)', '(n=30)')
    text = text.replace('**multi-seed means** (n=30).', '**multi-seed means** (n=30).')
    # after (n=5)->(n=30) the analysis line is already updated if it said n=5
    text = text.replace(
        'Unless noted, AE / OMIDIENT figures below are **multi-seed means** (n=5).',
        'Unless noted, AE / OMIDIENT figures below are **multi-seed means** (n=30).',
    )

    def _section_end(idx: int) -> int:
        """End of current section at the same heading depth as the anchor line."""
        line_end = text.find('\n', idx)
        heading = text[idx:line_end]
        # ### anchors stop at next ### or ##; ## anchors stop at next ##
        if heading.startswith('###'):
            pats = ('\n### ', '\n## ')
        else:
            pats = ('\n## ',)
        ends = []
        for pat in pats:
            j = text.find(pat, idx + 1)
            if j >= 0:
                ends.append(j)
        return min(ends) if ends else len(text)

    def swap_after_best(anchor_substr, rid, include_p, bold_delta=False, bold_cka=False,
                        extras='', own_label='Own-view recon'):
        nonlocal text
        idx = text.find(anchor_substr)
        if idx < 0:
            raise SystemExit('missing anchor: ' + anchor_substr)
        sect_end = _section_end(idx)
        best = text.find('**Best (eval_loss):**', idx, sect_end)
        start_search = best if best >= 0 else idx
        start = text.find('| concat(P,S) |', start_search, sect_end)
        if start < 0:
            raise SystemExit('no detail table after ' + anchor_substr)
        align = text.find('Alignment:', start, sect_end)
        if align < 0:
            raise SystemExit('no Alignment line after ' + anchor_substr)
        end = text.find('\n', align)
        pos = end + 1
        while pos < sect_end:
            line_end = text.find('\n', pos)
            line = text[pos:line_end] if line_end >= 0 else text[pos:]
            if line.startswith('Agreement') or line.startswith('`nmi_spectral'):
                end = line_end
                pos = line_end + 1
                continue
            break
        block = detail_table(rid, include_p=include_p) + '\n\n' + probes(
            rid, bold_delta=bold_delta, bold_cka=bold_cka, own_label=own_label
        )
        if extras:
            block += '\n' + extras
        text = text[:start] + block + text[end + 1 :]

    swap_after_best('## Baseline: MOCSS (AE)', 'mocss', include_p=False)
    swap_after_best('## Method 1 (4 networks) — with `b_m`', 'method1', include_p=True)
    swap_after_best(
        '## Method 1 VICReg ablation (no own network) — with `b_m`',
        'method1_vicreg',
        include_p=True,
    )
    swap_after_best(
        '## Method 2 (joint recon + VICReg) — AE private',
        'method2',
        include_p=False,
    )
    swap_after_best(
        '## Method 3 (spectral / graph shared) — v1 sweep',
        'method3',
        include_p=True,
        bold_delta=True,
        extras='`nmi_spectral_U` = 0.3873 ± 0.0000 (fixed spectral target)',
    )

    new_sec = (
        f'**Secondary (high concat NMI config, multi-seed):** `…_s1.0_r0.5_c0.0_…` → '
        f'concat NMI {D("method3_high_nmi", "nmi")} / `s_nmi` {D("method3_high_nmi", "s_nmi")} / '
        f'Δ X R² {D("method3_high_nmi", "probe_XA_S_minus_P_r2")} / '
        f'CKA {D("method3_high_nmi", "align_cka_mean")} '
        f'(single-seed “0.50 NMI” does not hold across seeds).'
    )
    text, n = re.subn(
        r'\*\*Secondary \(high concat NMI config, multi-seed\):\*\*.*',
        new_sec,
        text,
        count=1,
    )
    assert n == 1, n

    swap_after_best(
        '## Method 4 (invariant DEC cluster) — v1 sweep',
        'method4',
        include_p=True,
        bold_delta=True,
        bold_cka=True,
        extras=(
            f'Agreement diagnostics: `agree_symkl_mean` = {D("method4", "agree_symkl_mean")} | '
            f'`entropy_q_bar` = {D("method4", "entropy_q_bar")} '
            r'(vs $\ln 5 \approx 1.61$; not collapsed)'
        ),
    )
    # Keep README's previous ln notation if it used unicode — fix to match old style
    text = text.replace(
        r'(vs $\ln 5 \approx 1.61$; not collapsed)',
        '(vs \(\ln 5 ≈ 1.61\); not collapsed)',
    )

    fam = '\n'.join(
        [
            '| Method | Best config | mean(S) NMI | concat(P) NMI | concat(P,S) NMI | Δ X R² | X←S own | X←P own | X←[P;S] own | CKA | eval_loss |',
            '| ------ | ----------- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
            (
                f'| Method 2 (AE private) | `0.0004_0.0007_r1.5_c0.5_v0.1` | '
                f'{D("method2", "s_nmi")} | {D("method2", "p_nmi")} | {D("method2", "nmi")} | '
                f'{D("method2", "probe_XA_S_minus_P_r2")} | {D("method2", "probe_Xm_from_S_own_r2")} | '
                f'{D("method2", "probe_Xm_from_P_own_r2")} | {D("method2", "probe_Xm_from_PS_own_r2")} | '
                f'{D("method2", "align_cka_mean")} | {D("method2", "eval_loss")} |'
            ),
            (
                f'| Method 2 + OMIDIENT private | `0.0004_0.0007_r1.5_c0.5_v0.1_k4` | '
                f'{D("method2_omidient", "s_nmi")} | {D("method2_omidient", "p_nmi")} | '
                f'{D("method2_omidient", "nmi")} | {D("method2_omidient", "probe_XA_S_minus_P_r2")} | '
                f'{D("method2_omidient", "probe_Xm_from_S_own_r2")} | '
                f'{D("method2_omidient", "probe_Xm_from_P_own_r2")} | '
                f'{D("method2_omidient", "probe_Xm_from_PS_own_r2")} | '
                f'{D("method2_omidient", "align_cka_mean")} | {D("method2_omidient", "eval_loss")} |'
            ),
            (
                f'| OMIDIENT (reported / no \\(L_\\mathrm{{ortho}}\\)) | `0.0003_0.0005_4` (K=4) | '
                f'{D("omidient_reported", "s_nmi")} | {D("omidient_reported", "p_nmi")} | '
                f'{D("omidient_reported", "nmi")} | {D("omidient_reported", "probe_XA_S_minus_P_r2")} | '
                f'{D("omidient_reported", "probe_Xm_from_S_own_r2")} | '
                f'{D("omidient_reported", "probe_Xm_from_P_own_r2")} | '
                f'{D("omidient_reported", "probe_Xm_from_PS_own_r2")} | '
                f'{D("omidient_reported", "align_cka_mean")} | {D("omidient_reported", "eval_loss")} |'
            ),
            (
                f'| OMIDIENT (with \\(L_\\mathrm{{ortho}}\\), λ-best) | '
                f'`0.0003_0.0005_4_ortho_c2_r1.5_k1_o0.5` | '
                f'{D("omidient_ortho", "s_nmi")} | {D("omidient_ortho", "p_nmi")} | '
                f'{D("omidient_ortho", "nmi")} | {D("omidient_ortho", "probe_XA_S_minus_P_r2")} | '
                f'{D("omidient_ortho", "probe_Xm_from_S_own_r2")} | '
                f'{D("omidient_ortho", "probe_Xm_from_P_own_r2")} | '
                f'{D("omidient_ortho", "probe_Xm_from_PS_own_r2")} | '
                f'{D("omidient_ortho", "align_cka_mean")} | {D("omidient_ortho", "eval_loss")} |'
            ),
        ]
    )
    text, n = re.subn(
        r'\| Method \| Best config \| mean\(S\) NMI \| concat\(P\) NMI \| concat\(P,S\) NMI \| Δ X R² \| '
        r'X←S own \| X←P own \| X←\[P;S\] own \| CKA \| eval_loss \|\n'
        r'\| ------ \| ----------- \| ---: \| ---: \| ---: \| ---: \| ---: \| ---: \| ---: \| ---: \| ---: \|\n'
        r'(?:\|(?! ---).*?\n)+',
        lambda _m: fam + '\n',
        text,
        count=1,
    )
    assert n == 1, n

    swap_after_best(
        '### Method 2 + OMIDIENT private — top 10 / detail',
        'method2_omidient',
        include_p=True,
    )
    swap_after_best(
        '### OMIDIENT (reported / no',
        'omidient_reported',
        include_p=True,
    )

    # OMIDIENT ortho: detail table before Top-10; probes after Top-10
    idx = text.find('### OMIDIENT (with')
    start = text.find('| concat(P,S) |', idx)
    # stop before the Rank leaderboard (single-seed top-10 stays)
    rank = text.find('| Rank | Config |', start)
    if rank < 0:
        raise SystemExit('OMIDIENT ortho Rank table missing')
    # back up to start of blank line before Rank
    end_table = text.rfind('\n\n', start, rank)
    if end_table < 0:
        end_table = rank
    text = text[:start] + detail_table('omidient_ortho', include_p=True) + text[end_table:]
    probe = probes('omidient_ortho').replace('Probes:', 'Probes (best, multi-seed):')
    p0 = text.find('Probes (best, multi-seed):', idx)
    if p0 < 0:
        raise SystemExit('OMIDIENT ortho probes block missing')
    p1 = text.find('Alignment:', p0)
    p_end = text.find('\n', p1)
    text = text[:p0] + probe + text[p_end:]

    # Analysis narrative patches
    patches = [
        (
            '`concat(P) ≈ concat(P,S) ≈ 0.46` while `mean(S) ≈ 0.42`',
            '`concat(P) ≈ concat(P,S) ≈ 0.45–0.46` while `mean(S) ≈ 0.42`',
        ),
        (
            'does **not** beat MOCSS on `concat(P,S)` NMI (0.394 ± 0.035 vs 0.461 ± 0.008) and is only tied/slightly ahead on `mean(S)` (0.423 vs 0.418)',
            f'does **not** beat MOCSS on `concat(P,S)` NMI ({D("method1_vicreg", "nmi")} vs {D("mocss", "nmi")}) and is only tied/slightly ahead on `mean(S)` ({D("method1_vicreg", "s_nmi")} vs {D("mocss", "s_nmi")})',
        ),
        (
            'M1+`b_m` has `mean(S)` NMI (0.41) &gt; `concat(P)` NMI (0.24 ± 0.10)',
            f'M1+`b_m` has `mean(S)` NMI ({D("method1", "s_nmi")}) &gt; `concat(P)` NMI ({D("method1", "p_nmi")})',
        ),
        (
            'Multi-seed Δ X R² is near a wash (−0.04 ± 0.10), not the old single-seed −0.19; concat NMI is also weaker and noisier (0.32 ± 0.06)',
            f'Multi-seed Δ X R² is near a wash ({D("method1", "probe_XA_S_minus_P_r2")}), not the old single-seed −0.19; concat NMI is also weaker and noisier ({D("method1", "nmi")})',
        ),
        (
            'VICReg+`b_m` is stabler (Δ ≈ −0.06 ± 0.07)',
            f'VICReg+`b_m` is stabler (Δ ≈ {D("method1_vicreg", "probe_XA_S_minus_P_r2")})',
        ),
        (
            '`concat(P)` stays high (~0.39)',
            '`concat(P)` stays high (~0.40)',
        ),
        (
            '`concat(P)≈0.04` and `mean(S)≈0.43±0.05`',
            f'`concat(P)≈0.04` and `mean(S)≈{D("omidient_reported", "s_nmi")}`',
        ),
        (
            'multi-seed `concat(P,S)≈mean(S)≈0.43` and `concat(P)≈0.04`',
            f'multi-seed `concat(P,S)≈{D("omidient_ortho", "nmi")}`, `mean(S)≈{D("omidient_ortho", "s_nmi")}`, and `concat(P)≈0.04`',
        ),
        (
            'lowest `concat(P)` NMI among AE methods (~0.25) with still-high `mean(S)` NMI (~0.42) and solid own-view recon (X←S ≈ 0.35, X←P ≈ 0.43, X←[P;S] ≈ 0.35)',
            'lowest `concat(P)` NMI among AE methods (~0.28) with still-high `mean(S)` NMI (~0.43) and solid own-view recon (X←S ≈ 0.36, X←P ≈ 0.42, X←[P;S] ≈ 0.35)',
        ),
        (
            'Δ X R² ≈ −0.06, so foreign codes barely help predict \(X_A\)',
            f'Δ X R² ≈ {D("method1_vicreg", "probe_XA_S_minus_P_r2")}, so foreign codes barely help predict \\(X_A\\)',
        ),
        (
            '**M1 + `b_m`:** `concat(P)` NMI ~0.24 ± 0.10, own-view X←P R² ≈ 0.41 — \(P\) is **recon-friendly, not subtype-cluster-friendly**; own-shared X←S ≈ 0.29.',
            f'**M1 + `b_m`:** `concat(P)` NMI ~{D("method1", "p_nmi")}, own-view X←P R² ≈ 0.42 — \\(P\\) is **recon-friendly, not subtype-cluster-friendly**; own-shared X←S ≈ 0.30.',
        ),
    ]
    for old, new in patches:
        if old not in text:
            print('WARN missing:', old[:80])
        else:
            text = text.replace(old, new)

    leftovers = re.findall(r'n=5|21…25|\{21, 22, 23, 24, 25\}|5 training seeds|five training', text)
    README.write_text(text)
    print('Wrote', README)
    print('leftover 5-seed refs:', leftovers)


if __name__ == '__main__':
    main()
