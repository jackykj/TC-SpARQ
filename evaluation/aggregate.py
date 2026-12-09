"""One prediction per question. Report rates in [0, 1]."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from .score import CHOICE_LETTERS, DYNAMIC_TASKS, NOT_GIVEN, STATIC_TASKS, parse_letter, read_jsonl


def index(rows):
    result = {}
    for row in rows:
        key = row.get('qa_id') or row.get('id')
        if not key or key in result:
            raise ValueError(f'Missing or duplicate QA ID: {key}')
        result[key] = row
    return result


def score(gold, predictions):
    gold, predictions = index(gold), index(predictions)
    if not gold or gold.keys() != predictions.keys():
        raise ValueError('Gold and predictions must cover the same nonempty QA ID set.')
    tasks, present, interference = defaultdict(list), defaultdict(list), defaultdict(lambda: defaultdict(list))
    absent, missed, invalid = [], [], 0
    for key,g in gold.items():
        p = predictions[key]
        choices = g['choices']
        if 'choices' in p and choices != p['choices']:
            raise ValueError(f'Choice mismatch: {key}')
        t = g.get('qa_type') or g['question_type']
        if t not in STATIC_TASKS+DYNAMIC_TASKS:
            raise ValueError(t)
        letter = p.get('pred') or parse_letter(p.get('generation',''),len(choices))
        valid = bool(letter and len(letter)==1 and letter in CHOICE_LETTERS[:len(choices)])
        invalid += not valid
        ok = valid and letter == g['answer_letter']
        tasks[t].append(ok)
        interference[g.get('num_interferers')][t].append(ok)
        if g.get('is_absent_query') or g.get('answer')==NOT_GIVEN:
            absent.append(ok)
        else:
            present[t].append(ok)
            missed.append(valid and choices[ord(letter)-65]==NOT_GIVEN)
    def macro(names):
        return mean(mean(tasks[t]) for t in names) if all(t in tasks for t in names) else None
    return dict(n=len(gold),per_task={k:dict(n=len(v),accuracy=mean(v)) for k,v in tasks.items()},
                micro=sum(map(sum,tasks.values()))/len(gold),static=macro(STATIC_TASKS),dynamic=macro(DYNAMIC_TASKS),
                task_macro=macro(STATIC_TASKS+DYNAMIC_TASKS),parse_failures=invalid,
                by_interferers={str(k):dict(n=sum(map(len,v.values())),task_macro=mean(mean(x) for x in v.values())) for k,v in interference.items()},
                present_task_macro=mean(map(mean,present.values())) if present else None,
                absent_accuracy=mean(absent) if absent else None,present_fnr=mean(missed) if missed else None)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('gold',type=Path);p.add_argument('predictions',type=Path)
    a=p.parse_args()
    print(json.dumps(score(read_jsonl(a.gold),read_jsonl(a.predictions)),indent=2))
