"""Only vocabulary tables count as embeddings in mergekit's auto architecture. Pratinav Seth, Lexsi Labs AI Safety."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mergekit")
from mergekit.architecture.auto import _vocab_embed_names


class Tower(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.pos_embed = torch.nn.Embedding(2304, 8)


class Toy(torch.nn.Module):
    def __init__(self, tied=True):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(100, 8)
        self.model.visual = Tower()
        self.lm_head = torch.nn.Linear(8, 100, bias=False)
        if tied:
            self.lm_head.weight = self.model.embed_tokens.weight

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head


def test_position_embedding_is_not_a_vocab_table():
    names = _vocab_embed_names(Toy())
    assert "model.embed_tokens.weight" in names and "lm_head.weight" in names
    assert "model.visual.pos_embed.weight" not in names
