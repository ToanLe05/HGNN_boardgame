"""Validation-only policy probes shared by game evaluation adapters."""
import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def policy_diagnostics(agents, samples, forward, references=None, limit=64):
    """Probe the same bounded validation positions; never use test or rank agents.

    KL is D(reference || candidate), on the identical ordered legal action set.
    This measures a behavior change, not whether that change improves gameplay.
    """
    samples = list(samples)[:limit]
    if not samples:
        raise ValueError('Validation diagnostics require samples')
    if references is not None and len(references) != len(agents):
        raise ValueError('Diagnostic reference count mismatch')
    records = []
    for index, agent in enumerate(agents):
        ce = correct = entropy = kl = 0.
        for sample in samples:
            logits, _ = forward(agent, sample)
            logp = logits.log_softmax(0)
            p = logp.exp()
            target = torch.tensor([sample['target']], device=logits.device)
            ce += F.cross_entropy(logits[None], target).item()
            correct += int(logits.argmax()) == sample['target']
            entropy += (-(p*logp).sum().item()/math.log(len(p)) if len(p)>1 else 0.)
            if references is not None:
                old_logits, _ = forward(references[index], sample)
                old_logp = old_logits.to(logits).log_softmax(0)
                kl += (old_logp.exp()*(old_logp-logp)).sum().item()
        record = dict(candidate=index, positions=len(samples), cross_entropy=ce/len(samples),
                      accuracy=correct/len(samples), normalized_entropy=entropy/len(samples),
                      kl_from_reference=None if references is None else max(0., kl/len(samples)))
        if not all(math.isfinite(record[k]) for k in ('cross_entropy','accuracy','normalized_entropy')):
            raise ValueError('Nonfinite validation behavior diagnostics')
        if record['kl_from_reference'] is not None and not math.isfinite(record['kl_from_reference']):
            raise ValueError('Nonfinite policy drift')
        records.append(record)
    return dict(split='validation', limit=limit, selection_metric=False, records=records)
