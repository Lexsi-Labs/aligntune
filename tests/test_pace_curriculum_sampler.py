"""The PACE curriculum reaches TRL through a sampler, so the trainer keeps a plain dataset."""
from aligntune.backends.trl.rl.pace.curriculum import CurriculumSampler, install_curriculum_sampler


class _Curriculum:
    """Stands in for DynamicallySampledDataset: a length and the live row indices."""

    def __init__(self, indices):
        self.current_indices = list(indices)

    def __len__(self):
        return len(self.current_indices)


class _Trainer:
    """Stands in for a TRL GRPO trainer: its sampler repeats positions 0..len(dataset)-1."""

    train_dataset = ["plain", "rows"]

    def _get_train_sampler(self, dataset=None):
        return list(range(len(dataset if dataset is not None else self.train_dataset)))


def test_positions_map_through_the_current_indices():
    curriculum = _Curriculum([3, 3, 1, 0])
    trainer = _Trainer()
    install_curriculum_sampler(trainer, curriculum)
    sampler = trainer._get_train_sampler()
    assert isinstance(sampler, CurriculumSampler)
    assert len(sampler) == 4
    assert list(sampler) == [3, 3, 1, 0]


def test_a_refresh_applies_from_the_next_pass():
    curriculum = _Curriculum([0, 1, 2])
    trainer = _Trainer()
    install_curriculum_sampler(trainer, curriculum)
    sampler = trainer._get_train_sampler()
    assert list(sampler) == [0, 1, 2]
    curriculum.current_indices = [2, 2, 2]
    assert list(sampler) == [2, 2, 2]
