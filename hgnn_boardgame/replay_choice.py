"""Sample a legal action and report the probability actually used."""
import torch


def pick_replay_action(logits, names, temperature, generator=None):
    if temperature == 0:
        return names[int(logits.argmax())], 1.0
    probabilities = (logits / temperature).softmax(0)
    if generator is not None:
        probabilities = probabilities.cpu()
    index = int(torch.multinomial(probabilities, 1, generator=generator))
    return names[index], float(probabilities[index])
