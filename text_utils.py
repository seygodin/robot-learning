"""
A very simple vocabulary/encoding utility for actually tokenizing the instruction
string so it can be fed to the model.

"""
import re

PAD, UNK = "<pad>", "<unk>"
MAX_LEN = 20  # comfortably longer than the longest TASKS sentence (16 words)


def tokenize_words(text):
    return re.findall(r"[a-z]+", text.lower())


def build_vocab(sentences):
    words = set()
    for s in sentences:
        words.update(tokenize_words(s))
    vocab = [PAD, UNK] + sorted(words)
    return {w: i for i, w in enumerate(vocab)}


def encode(text, word2idx, max_len=MAX_LEN):
    """Returns: (ids, mask), both int lists of length max_len.
    mask[i]=1 means a real word, 0 means padding."""
    words = tokenize_words(text)[:max_len]
    ids = [word2idx.get(w, word2idx[UNK]) for w in words]
    mask = [1] * len(ids)
    pad_n = max_len - len(ids)
    ids = ids + [word2idx[PAD]] * pad_n
    mask = mask + [0] * pad_n
    return ids, mask