"""Join two representations of existing annotated rows; never create questions or options."""
import argparse
import json
from pathlib import Path
from .aggregate import index
from .score import read_jsonl


def merge(lalm, rich):
    opts = lalm['choices']
    idx = ord(lalm['answer']) - ord('A')
    if not 0 <= idx < len(opts) or opts != rich['choices'] or rich['answer'] != opts[idx]:
        raise ValueError(f"Gold/choice mismatch: {lalm['id']}")
    r = {**rich, **lalm['metadata']}
    label = r['queried_target_label']
    sid = r.get('target_source_id') or r.get('provenance', {}).get('target_source_id') or 'src_0'
    table = dict(r.get('label_metadata') or {})
    table.setdefault(sid, {'label_name': label})
    prov = r.get('provenance') or {}
    for s, name in zip(prov.get('interferer_source_ids', []), prov.get('interferer_labels', [])):
        table.setdefault(s, {'label_name': name})
    return dict(r, id=lalm['id'], qa_id=lalm['id'], choices=opts, answer=opts[idx],
                answer_idx=idx, answer_index=idx, answer_letter=lalm['answer'], question=lalm['question'],
                audio=lalm['audio'], audio_path=lalm['audio'], target_source_id=sid, target_label=label,
                label_metadata=table, source_ids=r.get('source_ids') or [sid], task=r.get('task') or r.get('task_group') or r['qa_type'],
                queried_events=r.get('queried_events') or [dict(name=label, source_id=sid, present=True)],
                question_type=r['qa_type'], lalm_source=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('format', choices=('smoss',))
    p.add_argument('lalm', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--rich', type=Path, required=True)
    a = p.parse_args()
    rows = index(read_jsonl(a.lalm))
    rich = index(read_jsonl(a.rich))
    if rows.keys() != rich.keys(): p.error('Mismatched QA IDs')
    result = (merge(r, rich[k]) for k,r in rows.items())
    with a.output.open('x') as out:
        for r in result:
            out.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')

if __name__ == '__main__':
    main()
