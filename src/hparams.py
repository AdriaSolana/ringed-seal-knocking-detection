from dataclasses import asdict, dataclass, fields
from overrides import override


class Hparams:
    @classmethod
    def from_dict(cls, data: dict):
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        obj = cls(**filtered)
        return obj

    def to_dict(self):
        return asdict(self)

    def mask(self):
        return self

    def __len__(self):
        return sum(
            getattr(self, f.name) is not None
            for f in fields(self)
        )

    def __repr__(self):
        params = ", ".join(
            f"{f.name}={getattr(self, f.name)!r}"
            for f in fields(self)
        )
        return f"{type(self).__name__}({params})"

    def __str__(self):
        return self.__repr__()


@dataclass
class SVMHparams(Hparams):
    C: float = 0.1
    kernel: str = "rbf"
    gamma: float | str = "scale"

    @override
    def mask(self):
        if self.kernel == "linear":
            self.gamma = None
        return self


@dataclass
class DNNHparams(Hparams):
    batch_size: int = 32
    dropout: float = 0.1
    shuffle: bool = True
    learning_rate: float = 1e-3
    weight_decay: float = 0
    patience: int = 5
    min_delta: float = 0.0001
    num_epochs: int = 50
    log_interval: int = 100