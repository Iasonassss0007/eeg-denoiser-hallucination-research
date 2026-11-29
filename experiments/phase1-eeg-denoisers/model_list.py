SEEDED = ("simple_cnn", "complex_cnn", "cgan", "cgan_adv10", "diffusion", "simple_cnn_globalnorm")
SEEDS = ("", "_seed1", "_seed2")
BASE = ("simple_cnn", "complex_cnn", "cgan", "cgan_adv1", "cgan_adv10", "diffusion", "simple_cnn_globalnorm")
ALL = BASE + tuple(f"{b}{s}" for b in SEEDED for s in SEEDS if s)


def replicates(base):
    return [f"{base}{s}" for s in SEEDS]
