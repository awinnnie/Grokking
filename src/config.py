P = 97
OP = "div"
TRAIN_FRAC = 0.5
N_LAYERS = 2
D_MODEL = 128
N_HEADS = 4
LR = 1e-3
WEIGHT_DECAY = 1.0
BETAS = (0.9, 0.98)
WARMUP_STEPS = 10
BATCH_SIZE = 512        # actual batch = min(512, half of train set)
MAX_STEPS = 100_000
EVAL_EVERY = 100
SEEDS = [0, 1, 2]
OP_TOKEN = 97
EQ_TOKEN = 98
VOCAB_SIZE = 99

WANDB_ENTITY = "awinnnie_"
WANDB_PROJECT = "grokking"