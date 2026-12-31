import json,os,hashlib,math
from pathlib import Path
from functools import lru_cache
from torch.utils.data import Sampler
def sha(x):return hashlib.sha256(x).hexdigest()
class AcrossEpochs(Sampler):
    def __init__(self,dataset):
        self.n=len(dataset)
        if self.n!=3000:raise ValueError(f"v3 length after loading/filter: {self.n}")
    def __iter__(self):
        for i in range(len(self)):yield i%self.n
    def __len__(self):return math.lcm(self.n,128)
@lru_cache(None)
def manifest():
    d=Path(os.environ['P24_DATA'])
    raw=(d/'train.jsonl').read_bytes()
    assert sha(raw)==os.environ['P24_DATA_SHA']
    rows=[(x['id'],sha(x['answer'].encode()),x['domain']) for x in map(json.loads,raw.splitlines())]
    assert len(rows)==len({x[0] for x in rows})==3000
    return rows
def planned(step,width):
    rows=manifest()
    return [rows[i%3000] for i in range((step-1)*width,step*width)]
def order(batch,step):
    width=int(os.environ['P24_ROLLOUT'])
    maxstep=int(os.environ['P24_STOP'])
    start=int(os.environ['LONG_RESUME_STEP'])
    allowed={48}
    assert 96<step<=maxstep==128 and width==128
    assert (step-1)*width%3000==(288+(step-97)*128)%3000
    expected=planned(step,width)
    ids=[str(x) for x in batch.non_tensor_batch['sample_id']]
    assert ids==[x[0] for x in expected],('unexpected batch order',step)
    assert [str(s) for s in batch.non_tensor_batch['domain']]==[x[2] for x in expected]
    assert [sha(str(s).encode()) for s in batch.non_tensor_batch['ground_truth']]==[x[1] for x in expected]
    print('P24_BATCH_OK',step,sha(json.dumps(ids).encode()),flush=True)
