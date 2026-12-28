import hashlib
import json

import numpy as np

from tools.summarize_vision_drift import summarize


def write_stage(root, stage, tensors):
    directory = root/'rank-00000'; directory.mkdir(parents=True, exist_ok=True)
    entries = []; offset = 0
    with (directory/f'{stage}.bin').open('wb') as f:
        for name, dtype, value in tensors:
            raw = np.asarray(value, dtype={'torch.float32':'<f4','torch.bfloat16':'<u2','torch.int16':'<i2'}[dtype]).tobytes()
            f.write(raw)
            entries.append({'name':name,'dtype':dtype,'shape':[len(value)],'global_shape':[len(value)],
                            'global_offset':[0],'numel':len(value),'offset':offset,'nbytes':len(raw),
                            'sha256':hashlib.sha256(raw).hexdigest()})
            offset += len(raw)
    (directory/f'{stage}.json').write_text(json.dumps({'rank':0,'stage':stage,'binary':f'{stage}.bin','entries':entries}))


def test_vision_drift_reports_tensors_and_reconstructs_master(tmp_path):
    roots = [tmp_path/'a', tmp_path/'b']
    name = 'vision_model.layer.weight'
    for index, root in enumerate(roots):
        for step in (1,2):
            write_stage(root,f'step-{step:03d}-grad',[(name,'torch.float32',[1.,2.+index])])
            write_stage(root,f'step-{step:03d}-weights',[(name,'torch.bfloat16',[0x3f80,0x4000])])
            write_stage(root,f'step-{step:03d}-optimizer',[(name+'::exp_avg','torch.float32',[1.,2.+index]),
                (name+'::exp_avg_sq','torch.float32',[1.,2.+index]),(name+'::master_param','torch.int16',[0,0])])
    result=summarize(roots[0],roots[1],world_size=1)
    assert len(result['tensors']) == 10
    grad=next(x for x in result['tensors'] if x['step']==1 and x['stage']=='grad')
    assert grad['different']==1 and grad['max_abs']==1 and grad['elements']==2
    assert abs(grad['relative_l2'] - 1/np.sqrt(5)) < 1e-12
    master=next(x for x in result['tensors'] if x['name'].endswith('::master_param'))
    assert master['different']==0 and master['relative_l2']==0
