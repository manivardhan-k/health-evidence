"""Build and freeze the second writer study from the existing licensed clinical library."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re

from evidence_agent import report
from evidence_agent.bioasq import write_json
from evidence_agent.pmc_library import LIBRARY_INDEX
from evidence_agent.question import analyze_question
from evidence_agent.retrieval import PassageSearch
from scripts.compare_qwen4_writer import request_contract
from scripts.qwen3_writer_study import CASES, file_hash, read

ROOT = Path('artifacts/qwen3-writer-round2')
SEED = 42173
# The endpoint names also provide natural wording for study-specific prompts.
ENDPOINTS = {
    'systolic blood pressure': r'systolic blood pressure|\bSBP\b',
    'diastolic blood pressure': r'diastolic blood pressure|\bDBP\b',
    'blood pressure': r'blood pressure|hypertension',
    'LDL cholesterol': r'LDL[- ]?(?:C|cholesterol)\b|low.density lipoprotein',
    'triglycerides': r'triglycerides?', 'body weight': r'weight loss|body weight|weight change',
    'blood sugar': r'HbA1c|glycat(?:ed|ion)|blood glucose|fasting glucose',
    'sleep quality': r'sleep quality|sleep efficiency|PSQI|insomnia',
    'sleep duration': r'sleep duration|total sleep time|sleep onset',
    'walking performance': r'walking (?:speed|distance)|gait speed|six.minute walk|6.minute walk|6MW[TD]',
    'muscle strength': r'muscle strength|grip strength|knee extensor strength',
    'pain': r'\bpain\b', 'physical function': r'physical function|functional capacity|balance',
    'quality of life': r'quality of life|health.related quality',
    'cardiovascular events': r'cardiovascular (?:risk|events)|coronary heart disease|stroke risk',
    'cognitive performance': r'cognitive (?:function|performance)|cognition|memory score',
    'mood': r'depress(?:ion|ive symptoms)|anxiety', 'aerobic fitness': r'aerobic (?:capacity|fitness)|peak oxygen|VO2(?:peak|max)',
    'waist circumference': r'waist circumference', 'insulin sensitivity': r'insulin resistance|insulin sensitivity',
    'physical activity': r'physical activity|activity levels', 'fatigue': r'\bfatigue\b',
}
ENDPOINTS = {name: re.compile(expr, re.I) for name, expr in ENDPOINTS.items()}
RESULT = re.compile(r'\b(?:lower|higher|improv\w*|increase[ds]?|decrease[ds]?|reduc\w+|associat\w+|differ(?:ed|ence\w*|ent)?|correlat\w+|favou?red|unchanged|no (?:effect|change)|significant\w*)\b', re.I)
EXCLUDE = re.compile(r'\b(?:mice|mouse|rats?|murine|in vitro|animal model|zebrafish|cell line|rodents?|in silico|rabbits?|viral|virus|pathogen|infectious|weapons?|suicide|abuse|overdose|transgenic)\b', re.I)
UNSUITABLE = re.compile(r'^(?:it|they|this|these|however|therefore|also|overall|furthermore|moreover|additionally|conclusions?\s*:|results?\s*:)|\b(?:will|aims? to|might|future research|warrant|should|we hypothesi|we assessed)\b', re.I)
REGISTRY = re.compile(r'\b(?:NCT\s?\d{8}|ISRCTN\s?\d{8}|ACTRN\s?\d{12,14}|ChiCTR[-\w]*\d{6,})\b', re.I)
FORMATS = ('What did the study titled “{title}” find about {a}?', 'In “{title}”, what happened to {a}?',
           'What does “{title}” report about {a}?')


def stable(value):
    return hashlib.sha256(f'{SEED}-{value}'.encode()).hexdigest()


def library():
    index = PassageSearch(LIBRARY_INDEX)
    rows = index._collection().get(include=['metadatas', 'documents'])
    result = defaultdict(list)
    for pid, text, meta in zip(rows['ids'], rows['documents'], rows['metadatas'], strict=True):
        result[meta['pmid']].append({**meta, 'text': text, 'passage_id': pid})
    return {pid: sorted(v, key=lambda p: p['passage_id']) for pid, v in result.items()}


def partition(papers, prior):
    # Link shared trial registrations, titles, and substantially repeated result excerpts before splitting.
    families = {p: p for p in papers}
    def root(p):
        while families[p] != p:
            p = families[p]
        return p
    seen = {}
    for pid, passages in sorted(papers.items()):
        keys = {'title:' + re.sub(r'\W+', '', passages[0]['title'].casefold())}
        for p in passages:
            keys.update('trial:' + re.sub(r'\s+', '', s.upper()) for s in REGISTRY.findall(p['text']))
            if 'result' in p['heading'].lower() and len(p['text']) > 150:
                keys.add('result:' + re.sub(r'\W+', '', p['text'].casefold()))
        for k in sorted(keys):
            if k in seen:
                a,b=sorted([root(pid), root(seen[k])]); families[b]=a
            else:
                seen[k]=pid
    groups = defaultdict(list)
    for pid in papers:
        groups[root(pid)].append(pid)
    pilot = {r['pmid']: r['id'][0] for r in prior}
    splits = {}
    for family, members in sorted(groups.items()):
        used = {pilot[p] for p in members if p in pilot}
        if used:
            split = 'pilot'  # Admit only explicit old train/validation cases, never unrelated members or old test papers.
        else:
            bucket = int(stable(family)[:8],16) % 100
            split = 'reserved' if bucket < 25 else ('validation' if bucket < 40 else 'train')
        for pid in members:
            splits[pid] = {'family':family,'split':split}
    return splits


def source_findings(passages):
    if EXCLUDE.search(' '.join(p['title'] + ' ' + p['text'] for p in passages)):
        return []
    choices=[]
    for p in passages:
        if p['heading'].lower() not in {'results','results and conclusions','main results','findings','conclusions','conclusion'}:
            continue
        protected = re.sub(r'\b(vs|e\.g|i\.e|et al)\.', r'\1∯', p['text'], flags=re.I)
        for sentence in re.split(r'(?<=[.!?])\s+(?=[A-Z])', protected):
            sentence = sentence.replace('∯','.')
            sentence=' '.join(sentence.split()).strip()
            if not 9 <= len(sentence.split()) <= 45 or not RESULT.search(sentence) or UNSUITABLE.search(sentence):
                continue
            if not sentence.endswith('.') or sentence.lower().endswith('vs.') or not re.match(r'^[A-Z][a-zA-Z-]+[ ,]',sentence):
                continue
            if sentence.count('(')!=sentence.count(')') or sentence.count('[')!=sentence.count(']'):
                continue
            if re.search(r'\b(?:was defined|was calculated|were estimated|aimed to|was designed|may|could|should|will|can potentially)\b',sentence,re.I):
                continue
            topics=[key for key,pat in ENDPOINTS.items() if pat.search(sentence)]
            if topics:
                choices.append((topics[0],sentence,p['passage_id']))
    return choices


def finding(text, passage):
    return {'statement':text, 'passage_ids':[passage]}


def make_examples(papers, groups, split, cap):
    selected=[]; counts=Counter(); seen_families=set()
    candidates=sorted((p for p in papers if groups[p]['split']==split),key=stable)
    viable={p:source_findings(papers[p]) for p in candidates}
    # Balance endpoints by selecting the least represented eligible type for each paper.
    for ceiling in range(1,cap+1):
        for pid in candidates:
            family=groups[pid]['family']
            if family in seen_families or not viable[pid]:
                continue
            topic,sentence,ref=min(viable[pid],key=lambda v:(counts[v[0]],len(v[1]),stable(v[1])))
            if counts[topic]>=ceiling: continue
            counts[topic]+=1; seen_families.add(family)
            title=papers[pid][0]['title'].rstrip('.')
            study=f'“{title}”'
            q=FORMATS[len(selected)%len(FORMATS)].format(title=title,a=topic)
            base={'pmid':pid,'question':q,'findings':[finding(sentence,ref)],'kind':'source-result','topic':topic}
            selected.append(base)
            if len(seen_families)%3==0:
                other=next((v for v in viable[pid] if v[0]!=topic and v[1]!=sentence and not ENDPOINTS[v[0]].search(sentence) and not ENDPOINTS[topic].search(v[1])),None)
                if other:
                    parts=[f'What did {study} report about {topic}?',f'What did the same study report about {other[0]}?']
                    selected.append({**base,'question':' '.join(parts),'parts':parts,'findings':[finding(sentence,ref),finding(other[1],other[2])],'kind':'two-outcomes'})
            if len(seen_families)%6==0:
                # The question asks about this specific paper and its excerpts will be removed.
                selected.append({**base,'question':f'According to {study}, what was the result for {topic}?','findings':[],'kind':'missing-paper'})
            if len(seen_families)%7==0:
                # Explicitly mark a second, absent outcome while answering the known one.
                absent=next(t for t in ENDPOINTS if t!=topic and not ENDPOINTS[t].search(' '.join(p['title']+' '+p['text'] for p in papers[pid])))
                parts=[f'What did {study} find about {topic}?',f'What did that same study find about {absent}?']
                selected.append({**base,'question':' '.join(parts),'parts':parts,'unanswered_parts':parts[1:],'kind':'partial'})
            if len(seen_families)>=cap:return selected
    return selected


def assemble(case, papers, pool, limit):
    pid=case['pmid']; ids={s for f in case['findings'] for s in f['passage_ids']}
    if len(pool)<3: raise ValueError('Too few distractor papers')
    terms=set(re.findall(r'[a-z]{4,}',case['question'].lower()))
    def order(p):
        vocab=set(re.findall(r'[a-z]{4,}', (p['text']+' '+p['title']).lower()))
        return (-len(terms & vocab),stable(p['passage_id']+case['id']))
    own=sorted(papers[pid],key=order); selected={p['passage_id']:p for p in own if p['passage_id'] in ids}
    if set(selected)!=ids: raise ValueError(f'Missing citations for {case["id"]}')
    if case['kind']!='missing-paper':
        for p in own:
            if len(selected)>=max(2,limit//2): break
            selected[p['passage_id']]=p
    other=[p for other in pool if other!=pid for p in papers[other]]
    for p in sorted(other,key=order):
        if len(selected)>=limit: break
        selected[p['passage_id']]=p
    passages=list(selected.values()); random.Random(stable(case['id'])).shuffle(passages)
    if len(passages)!=limit: raise ValueError(case['id'])
    return passages


def save_case(case, passages, *, verify=False):
    analysis=analyze_question(case['question']);ctx={**case,'passages':passages,'answer_depth':report._answer_depth(analysis)}
    ctx['contract']=request_contract(ctx)
    path = ROOT / 'contexts' / f'{case["id"]}.json'
    if verify:
        if read(path) != ctx:
            raise ValueError(f"Reconstructed context differs from {path}")
    else:
        write_json(path, ctx)
    parts=case.get('parts') or (analysis.sub_questions if len(analysis.sub_questions)==len(case['findings']) else [])
    target={'answerable':bool(case['findings']),'statements':[], 'limitations':[], 'unanswered_parts':case.get('unanswered_parts',[])}
    for i,f in enumerate(case['findings']):
        target['statements'].append({**f,'question_parts':[parts[i] if i<len(parts) else case['question']]})
    if target['unanswered_parts']:target['partial']=True
    report._resolve_draft(case['question'],passages,target)
    return {'messages':ctx['contract']['messages'],'answer':json.dumps(target,ensure_ascii=False)}


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'freeze.json').exists(): raise FileExistsError('Prepared dataset already frozen.')
    papers=library(); write_json(ROOT/'passages.json',papers)
    prior=[json.loads(s) for s in CASES.read_text().splitlines()]; groups_cache=partition(papers,prior)
    write_json(ROOT/'paper-splits.json',groups_cache)
    manifest={'seed':SEED,'library_sha256':file_hash(LIBRARY_INDEX/'index.json'),'pilot_labels_sha256':file_hash(CASES),'splits_sha256':file_hash(ROOT/'paper-splits.json'),'cases':{},'groups':{}}
    pools={}
    for split,prefix,old,cap in [('train','T','T',100),('validation','V','V',12)]:
        cases=[{**r,'kind':'reviewed-pilot'} for r in prior if r['id'][0]==old]
        cases+=make_examples(papers,groups_cache,split,cap)
        extra=Path('data/qwen3_writer_round2_training.jsonl')
        if extra.exists():
            manifest['reviewed_supplement_sha256']=file_hash(extra)
            for line in extra.read_text().splitlines():
                row=json.loads(line)
                if groups_cache[row['pmid']]['split']!=row['split']:raise ValueError('Supplement in wrong paper split')
                if row['split']==split:cases.append({**row,'kind':'reviewed-new'})
        pool={r['pmid'] for r in cases};pools[split]=pool
        rows=[]; labels=[]; n_passages=Counter()
        for i,case in enumerate(cases,1):
            limit=8 if split=='validation' else (4,6,8,8)[(i-1)%4]
            case={**case,'id':f'{prefix}{i:03}'}; passages=assemble(case,papers,pool,limit)
            rows.append(save_case(case,passages)); labels.append(case);n_passages[limit]+=1
            manifest['cases'][case['id']]=file_hash(ROOT/'contexts'/f'{case["id"]}.json')
        path=ROOT/f'{split}.jsonl';path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));manifest[f'{split}_sha256']=file_hash(path)
        write_json(ROOT/f'{split}-labels.json',labels)
        manifest['groups'][split]={'questions':len(cases),'papers':len(pool),'kinds':dict(Counter(r['kind'] for r in labels)),'excerpts':dict(n_passages),'topics':dict(Counter(r.get('topic','reviewed') for r in labels))}
    if {groups_cache[p]['family'] for p in pools['train']} & {groups_cache[p]['family'] for p in pools['validation']}:raise ValueError('Study family crossed train and validation')
    if pools['train'] & {r['pmid'] for r in prior if r['id'][0]!='T'}:raise ValueError('Pilot evaluation paper leaked')
    write_json(ROOT/'freeze.json',manifest);print(json.dumps(manifest['groups'],indent=2),flush=True)


def prepare_holdout():
    """Freeze hand-written held-out cases, or verify a previously frozen set."""
    labels = Path('data/qwen3_writer_round2_holdout.tsv')
    with labels.open(encoding='utf-8', newline='') as source:
        rows = list(csv.DictReader(source, delimiter='\t'))
    papers = read(ROOT / 'passages.json')
    split = read(ROOT / 'paper-splits.json')
    ids = {row['pmid'] for row in rows}
    if len(ids) != len(rows) or len({split[p]['family'] for p in ids}) != len(ids):
        raise ValueError('Holdout contains repeated papers or study families')
    if any(split[p]['split'] != 'reserved' for p in ids):
        raise ValueError('All holdout papers must belong to the reserved partition')
    frozen = ROOT / 'test-freeze.json'
    verify = frozen.is_file()
    manifest = {'labels_sha256': file_hash(labels), 'test_pmids': sorted(ids), 'cases': {}}
    for i, row in enumerate(rows, 1):
        cid = f'H{i:02}'
        results = []
        for entry in filter(None, row['findings'].split('|')):
            number, sentence = entry.split(':', 1)
            results.append(finding(sentence, row['pmid'] + ':' + number))
        case = {**row, 'id': cid, 'findings': results}
        passages = assemble(case, papers, ids, 8)
        save_case(case, passages, verify=verify)
        manifest['cases'][cid] = file_hash(ROOT / 'contexts' / f'{cid}.json')
    if verify:
        if read(frozen) != manifest:
            raise ValueError('Reconstructed holdout differs from the original manifest')
    else:
        write_json(frozen, manifest)
    print(f'Verified {len(rows)} held-out paper contexts.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--holdout', action='store_true')
    if cli.parse_args().holdout:
        prepare_holdout()
    else:
        prepare()
