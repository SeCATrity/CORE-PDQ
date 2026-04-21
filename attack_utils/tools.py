import torch
def batch_hash(hash_fn, inp):
    if len(inp.shape) == 5:
        hashes_ = list()
        for batch in inp:
            hashes_.append(batch_hash(hash_fn, batch))
        return torch.stack(hashes_).to(inp.device)
    elif len(inp.shape) == 4:
        hashes = list()
        for batch in inp:
            hashes.append(hash_fn(batch.cpu()))
        return torch.stack(hashes).to(inp.device)
    assert False, 'Too many dimensions'

def threaded_batch_hash(hash_fn, inp, p = None):
    if not p: return batch_hash(hash_fn, inp)
    if len(inp.shape) == 5:
        hashes = torch.stack(p.map(hash_fn, torch.flatten(inp, end_dim=1)))
        hashes = hashes.reshape(inp.shape[:2] + hashes.shape[-3:]).to(inp.device)
        return hashes
        # return torch.stack([threaded_batch_hash(hash_fn, batch) for batch in inp]).to(inp.device)
    elif len(inp.shape) == 4:
        return torch.stack(p.map(hash_fn, inp)).to(inp.device)
    assert False, 'Too many dimensions'
