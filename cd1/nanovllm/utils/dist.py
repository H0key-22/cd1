"""Single-GPU stand-in for `torch.distributed`, so the engine ignores the process group of the trainer."""


def get_world_size(group=None) -> int:
    return 1


def get_rank(group=None) -> int:
    return 0


def barrier(*args, **kwargs) -> None:
    pass


def destroy_process_group(*args, **kwargs) -> None:
    pass
