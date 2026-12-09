import unittest
from evaluation.aggregate import score
from evaluation.score import DYNAMIC_TASKS, NOT_GIVEN, STATIC_TASKS, parse_letter


class ProtocolTests(unittest.TestCase):
    def test_macro_and_detection_have_different_denominators(self):
        rows=[]
        for i,t in enumerate(STATIC_TASKS+DYNAMIC_TASKS):
            rows.append(dict(qa_id=str(i), qa_type=t, choices=['right',NOT_GIVEN],
                             answer_letter='A', is_absent_query=False, num_interferers=3))
        rows.append(dict(rows[0],qa_id='abs',answer_letter='B',is_absent_query=True))
        preds=[dict(qa_id=r['qa_id'],pred='A') for r in rows]
        preds[0]['pred']=None
        preds[1]['pred']='B'
        preds[-1]['pred']='B'
        s=score(rows,preds)
        self.assertEqual(s['parse_failures'],1)
        self.assertAlmostEqual(s['micro'],11/13)
        self.assertAlmostEqual(s['task_macro'],10.5/12)
        self.assertAlmostEqual(s['static'],4.5/6)
        self.assertEqual(s['dynamic'],1)
        self.assertAlmostEqual(s['present_task_macro'],10/12)
        self.assertEqual(s['absent_accuracy'],1)
        self.assertAlmostEqual(s['present_fnr'],1/12)
        self.assertRaises(ValueError,score,rows,preds[:-1])
        self.assertRaises(ValueError,score,rows,preds+[preds[0]])

    def test_scoring_fallback_uses_supplied_choices(self):
        self.assertIsNone(parse_letter('???',3))
        self.assertEqual(parse_letter('B',3),'B')
        self.assertIsNone(parse_letter('I',8))
        self.assertEqual(parse_letter('I',9),'I')

    def test_spatial_tokens_match_prompt_slots(self):
        import torch
        from smoss_audio.adapter import MinimalEventSpatialTokenAdapter
        from smoss_audio.qa import EVENT_SPATIAL_TOKEN, build_spatial_prompt

        adapter = MinimalEventSpatialTokenAdapter(8, 16, num_spatial_tokens=4).eval()
        memory = torch.arange(2 * 100 * 8, dtype=torch.float32).reshape(2, 1, 100, 8)
        with torch.no_grad():
            tokens, _ = adapter(memory, event_mask=torch.tensor([[True], [False]]))
        prompt = build_spatial_prompt({"question": "Where?", "choices": ["left", "right"]},
                                      ["alarm"], num_tokens=4)
        self.assertEqual(tokens.shape, (2, prompt.count(EVENT_SPATIAL_TOKEN), 16))
        self.assertEqual(tokens.shape[1], 4)
        self.assertTrue(torch.isfinite(tokens).all())
        self.assertGreater(torch.count_nonzero(tokens[0]).item(), 0)
        self.assertEqual(torch.count_nonzero(tokens[1]).item(), 0)
