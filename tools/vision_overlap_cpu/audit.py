"""Check the captured CPU probe observations, not model or GPU correctness."""
import json
import sys


def audit(path):
    result = json.load(open(path, encoding='utf-8'))
    assert result['backend'] == 'gloo' and result['world_size'] == 2
    summary = []
    for rank, results in enumerate(result['rank_results']):
        for name, entry in results.items():
            assert 'error' not in entry, (rank, name, entry)
        for mode in ('deterministic', 'random'):
            for ckpt in (0, 1):
                suffix = f'{mode}_ckpt{ckpt}'
                base = results[f'baseline_{suffix}']['result']
                ahead = results[f'lookahead_{suffix}']['result']
                serial = results[f'lookahead_safe_flag_{suffix}']['result']
                early = results[f'lookahead_before_language_{suffix}']['result']
                for step, (b, a, s, e) in enumerate(zip(base, ahead, serial, early, strict=True)):
                    assert len(b['rs']) == len(s['rs']) == 1
                    assert b['rs'][0]['at'].endswith(':B3') and s['rs'][0]['at'].endswith(':B3')
                    assert [x['at'].split(':')[-1] for x in a['rs']] == ['B2', 'B3']
                    assert [x['at'].split(':')[-1] for x in e['rs']] == ['B2', 'B3']
                    for field in ('intermediate_grad', 'grad', 'before', 'after',
                                  'vision_random', 'language_random', 'rng_state',
                                  'version_before', 'version_after'):
                        assert b[field] == s[field], (rank, suffix, step, field)
                    if mode == 'random':
                        assert b['vision_random'] != e['vision_random']
                        assert b['language_random'] != e['language_random']
                        assert b['rng_state'] == e['rng_state']
                        if ckpt:
                            for entry in (b, a, s, e):
                                assert len(entry['vision_random']) == 4
                                assert all(len(samples) == 2 and samples[0] == samples[1]
                                           for samples in entry['vision_random'].values())
                    summary.append({'rank': rank, 'mode': mode, 'checkpoint': ckpt, 'step': step,
                                    'baseline_rs': 1, 'lookahead_rs': 2, 'serial_reset_rs': 1,
                                    'lookahead_grad_equal': a['grad'] == b['grad'],
                                    'serial_all_observed_equal': True,
                                    'early_vision_rng_equal': e['vision_random'] == b['vision_random'],
                                    'early_language_rng_equal': e['language_random'] == b['language_random'],
                                    'early_final_rng_equal': e['rng_state'] == b['rng_state']})
    return {'torch_version': result['torch_version'], 'summary': summary}


if __name__ == '__main__':
    print(json.dumps(audit(sys.argv[1]), indent=2))
